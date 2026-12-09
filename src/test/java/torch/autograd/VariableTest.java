package torch.autograd;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import torch.FastTensorFactory;
import torch.Tensor;
import torch.TensorFactory;

/**
 * Tests for {@link Variable}.
 *
 * <p>Most tests are gradient checks: each input element is nudged up and down by a
 * small amount, the change in the output gives a numerical derivative, and that
 * is compared with the gradient {@link Variable#backward()} computed. If every
 * operation passes, gradients through any combination of them are correct too.</p>
 */
class VariableTest {

    private static final TensorFactory F = new FastTensorFactory();
    /** Step size for the numerical derivative. Large-ish because tensors are 32-bit floats. */
    private static final float H = 1e-2f;
    /** Allowed relative difference between the two derivatives. */
    private static final float TOL = 2e-3f;

    // ------------------------------------------------------------------ helpers

    /** A tensor of the given shape filled with random values in [lo, hi). */
    private static Tensor random(long seed, float lo, float hi, int... shape) {
        Random r = new Random(seed);
        int n = 1;
        for (int d : shape) {
            n *= d;
        }
        float[] v = new float[n];
        for (int i = 0; i < n; i++) {
            v[i] = lo + (hi - lo) * r.nextFloat();
        }
        return F.create(v, shape);
    }

    /**
     * Checks the gradients of {@code f} with respect to every input. {@code f} must
     * return a one-element variable; wrap a larger result in a weighted sum first.
     */
    private static void gradCheck(Function<Variable[], Variable> f, Tensor... inputs) {
        Variable[] params = new Variable[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            params[i] = Variable.parameter(inputs[i]);
        }
        f.apply(params).backward();

        for (int p = 0; p < inputs.length; p++) {
            float[] base = inputs[p].toArray();
            assertNotNull(params[p].grad(), "input " + p + " got no gradient");
            float[] analytic = params[p].grad().toArray();
            assertArrayEquals(inputs[p].shape(), params[p].grad().shape(),
                    "gradient shape of input " + p);
            for (int k = 0; k < base.length; k++) {
                double up = evaluate(f, inputs, p, k, base[k] + H);
                double down = evaluate(f, inputs, p, k, base[k] - H);
                double numeric = (up - down) / (2 * H);
                double scale = Math.max(1.0, Math.max(Math.abs(numeric), Math.abs(analytic[k])));
                assertEquals(numeric, analytic[k], TOL * scale,
                        "d/d input " + p + "[" + k + "]");
            }
        }
    }

    /** Runs {@code f} with element {@code k} of input {@code p} replaced by {@code value}. */
    private static double evaluate(Function<Variable[], Variable> f, Tensor[] inputs, int p, int k,
            float value) {
        Variable[] vars = new Variable[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            Tensor t = inputs[i];
            if (i == p) {
                float[] changed = t.toArray();
                changed[k] = value;
                t = F.create(changed, t.shape());
            }
            vars[i] = Variable.constant(t);
        }
        return f.apply(vars).item();
    }

    /**
     * Reduces a result to one number with fixed random weights, so every element's
     * gradient is different and a mix-up between elements would be caught.
     */
    private static Variable weightedSum(Variable v) {
        return v.mul(Variable.constant(random(99, -1f, 1f, v.shape()))).sumAll();
    }

    // ------------------------------------------------------------ elementwise

    @Test
    void addWithBroadcastingAddsGradientsBackOverStretchedDimensions() {
        gradCheck(v -> weightedSum(v[0].add(v[1])), random(1, -1, 1, 3, 4), random(2, -1, 1, 4));
    }

    @Test
    void subGivesNegativeGradientToTheRightOperand() {
        gradCheck(v -> weightedSum(v[0].sub(v[1])), random(3, -1, 1, 2, 3), random(4, -1, 1, 2, 1));
    }

    @Test
    void mulUsesTheOtherOperandAsTheLocalDerivative() {
        gradCheck(v -> weightedSum(v[0].mul(v[1])), random(5, -1, 1, 3, 3), random(6, -1, 1, 3, 3));
    }

    @Test
    void divHandlesBothNumeratorAndDivisor() {
        gradCheck(v -> weightedSum(v[0].div(v[1])), random(7, -1, 1, 2, 3), random(8, 1, 2, 2, 3));
    }

    @Test
    void scalarAddAndMul() {
        gradCheck(v -> weightedSum(v[0].mul(3f).add(2f)), random(9, -1, 1, 4));
    }

    @Test
    void expLogTanhSqrtPow() {
        gradCheck(v -> weightedSum(v[0].exp()), random(10, -1, 1, 5));
        gradCheck(v -> weightedSum(v[0].log()), random(11, 0.5f, 2, 5));
        gradCheck(v -> weightedSum(v[0].tanh()), random(12, -2, 2, 5));
        gradCheck(v -> weightedSum(v[0].sqrt()), random(13, 0.5f, 2, 5));
        gradCheck(v -> weightedSum(v[0].pow(3f)), random(14, -1, 1, 5));
    }

    // ------------------------------------------------------------- reductions

    @Test
    void sumAndMeanAlongEachAxis() {
        gradCheck(v -> weightedSum(v[0].sum(0)), random(15, -1, 1, 3, 4));
        gradCheck(v -> weightedSum(v[0].sum(1)), random(16, -1, 1, 3, 4));
        gradCheck(v -> weightedSum(v[0].mean(1)), random(17, -1, 1, 3, 4));
    }

    // --------------------------------------------------------- linear algebra

    @Test
    void matmulGradientsForBothMatrices() {
        gradCheck(v -> weightedSum(v[0].matmul(v[1])), random(18, -1, 1, 3, 4),
                random(19, -1, 1, 4, 2));
    }

    @Test
    void transposeReshapeSliceConcat() {
        gradCheck(v -> weightedSum(v[0].transpose(0, 1)), random(20, -1, 1, 2, 3));
        gradCheck(v -> weightedSum(v[0].reshape(3, 2)), random(21, -1, 1, 2, 3));
        gradCheck(v -> weightedSum(v[0].slice(1, 1, 3)), random(22, -1, 1, 2, 4));
        gradCheck(v -> weightedSum(Variable.concat(1, v[0], v[1])), random(23, -1, 1, 2, 2),
                random(24, -1, 1, 2, 3));
        gradCheck(v -> weightedSum(Variable.concat(0, v[0], v[1])), random(25, -1, 1, 1, 3),
                random(26, -1, 1, 2, 3));
    }

    // --------------------------------------------------------- neural-net pieces

    @Test
    void softmaxRowsSumToOneAndHaveCorrectGradients() {
        Variable p = Variable.constant(random(27, -3, 3, 2, 5)).softmax(1);
        float[] values = p.data().toArray();
        for (int row = 0; row < 2; row++) {
            float total = 0;
            for (int j = 0; j < 5; j++) {
                total += values[row * 5 + j];
            }
            assertEquals(1f, total, 1e-5f);
        }
        gradCheck(v -> weightedSum(v[0].softmax(1)), random(28, -2, 2, 2, 5));
    }

    @Test
    void layerNormGradientsForInputScaleAndShift() {
        gradCheck(v -> weightedSum(v[0].layerNorm(v[1], v[2], 1e-5f)),
                random(29, -2, 2, 3, 4), random(30, 0.5f, 1.5f, 4), random(31, -0.5f, 0.5f, 4));
    }

    @Test
    void geluMatchesFunctionalAndHasCorrectGradient() {
        Tensor x = random(32, -3, 3, 6);
        assertArrayEquals(torch.Functional.gelu(x).toArray(),
                Variable.constant(x).gelu().data().toArray(), 1e-5f);
        gradCheck(v -> weightedSum(v[0].gelu()), random(33, -3, 3, 6));
    }

    @Test
    void embeddingCopiesRowsAndCollectsGradientsForRepeatedTokens() {
        Tensor table = random(34, -1, 1, 5, 3);
        Variable out = Variable.embedding(Variable.constant(table), new int[] {4, 0, 4});
        assertArrayEquals(table.slice(0, 4, 5).toArray(), out.data().slice(0, 0, 1).toArray(), 0f);
        gradCheck(v -> weightedSum(Variable.embedding(v[0], new int[] {4, 0, 4, 2})), table);
    }

    @Test
    void embeddingRejectsTokensOutsideTheVocabulary() {
        Variable table = Variable.parameter(random(35, -1, 1, 3, 2));
        assertThrows(IndexOutOfBoundsException.class,
                () -> Variable.embedding(table, new int[] {3}));
    }

    @Test
    void crossEntropyMatchesTheDefinitionAndItsGradient() {
        Tensor logits = random(36, -2, 2, 3, 4);
        int[] targets = {1, 3, 0};
        // -mean(log softmax(logits)[i, target_i]), computed the slow obvious way
        Variable logProbs = Variable.constant(logits).softmax(1).log();
        float expected = 0;
        for (int i = 0; i < 3; i++) {
            expected -= logProbs.data().get(i, targets[i]);
        }
        expected /= 3;
        assertEquals(expected, Variable.crossEntropy(Variable.constant(logits), targets).item(),
                1e-5f);
        gradCheck(v -> Variable.crossEntropy(v[0], targets), logits);
    }

    @Test
    void crossEntropyIsStableForHugeLogits() {
        Tensor logits = F.create(new float[] {1000f, 0f, -1000f}, new int[] {1, 3});
        float loss = Variable.crossEntropy(Variable.constant(logits), new int[] {0}).item();
        assertEquals(0f, loss, 1e-5f);
    }

    @Test
    void crossEntropyRejectsMismatchedShapes() {
        Variable logits = Variable.parameter(random(37, -1, 1, 2, 3));
        assertThrows(IllegalArgumentException.class,
                () -> Variable.crossEntropy(logits, new int[] {0}));
        assertThrows(IllegalArgumentException.class,
                () -> Variable.crossEntropy(logits, new int[] {0, 3}));
    }

    // ------------------------------------------------------------ the graph

    @Test
    void variableUsedTwiceGetsBothGradientsAdded() {
        // y = x * x, so dy/dx = 2x
        Variable x = Variable.parameter(F.create(new float[] {3f}, new int[] {1}));
        x.mul(x).backward();
        assertEquals(6f, x.grad().toArray()[0], 1e-6f);
    }

    @Test
    void gradientsAccumulateAcrossBackwardCallsUntilZeroGrad() {
        Variable x = Variable.parameter(F.create(new float[] {2f}, new int[] {1}));
        x.mul(5f).backward();
        x.mul(5f).backward();
        assertEquals(10f, x.grad().toArray()[0], 1e-6f);
        x.zeroGrad();
        assertNull(x.grad());
    }

    @Test
    void constantsGetNoGradient() {
        Variable w = Variable.parameter(F.create(new float[] {2f}, new int[] {1}));
        Variable c = Variable.constant(F.create(new float[] {4f}, new int[] {1}));
        w.mul(c).backward();
        assertNull(c.grad());
        assertFalse(c.requiresGrad());
        assertEquals(4f, w.grad().toArray()[0], 1e-6f);
    }

    @Test
    void backwardNeedsOneElementResult() {
        Variable x = Variable.parameter(random(38, -1, 1, 2, 2));
        assertThrows(IllegalStateException.class, x::backward);
        assertThrows(IllegalStateException.class, x::item);
    }

    @Test
    void deepChainsDoNotOverflowTheStack() {
        Variable x = Variable.parameter(F.create(new float[] {1f}, new int[] {1}));
        Variable y = x;
        for (int i = 0; i < 20_000; i++) {
            y = y.add(0f);
        }
        y.backward();
        assertEquals(1f, x.grad().toArray()[0], 1e-6f);
    }

    @Test
    void tinyLinearModelLearnsWithPlainGradientDescent() {
        // Learn y = 2x + 1 from four points; the loss must fall a lot.
        Variable w = Variable.parameter(F.create(new float[] {0f}, new int[] {1, 1}));
        Variable b = Variable.parameter(F.create(new float[] {0f}, new int[] {1}));
        Variable xs = Variable.constant(F.create(new float[] {0, 1, 2, 3}, new int[] {4, 1}));
        Variable ys = Variable.constant(F.create(new float[] {1, 3, 5, 7}, new int[] {4, 1}));
        float first = 0;
        float last = 0;
        for (int step = 0; step < 300; step++) {
            Variable loss = xs.matmul(w).add(b).sub(ys).pow(2f).sumAll().mul(0.25f);
            if (step == 0) {
                first = loss.item();
            }
            last = loss.item();
            w.zeroGrad();
            b.zeroGrad();
            loss.backward();
            w = Variable.parameter(w.data().sub(w.grad().mul(0.05f)));
            b = Variable.parameter(b.data().sub(b.grad().mul(0.05f)));
        }
        assertTrue(last < first / 100, "loss went from " + first + " to " + last);
        assertEquals(2f, w.data().toArray()[0], 0.05f);
        assertEquals(1f, b.data().toArray()[0], 0.1f);
    }
}
