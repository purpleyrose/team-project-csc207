package model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import torch.FastTensorFactory;
import torch.Tensor;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

/** Tests for {@link CausalSelfAttention}. */
class CausalSelfAttentionTest {

    /** Creates test tensors. */
    private static final TensorFactory FACTORY = new FastTensorFactory();
    /** Tolerance for comparing floats that went through different arithmetic. */
    private static final float EPS = 1e-5f;
    /** Columns per token in most tests. */
    private static final int D_MODEL = 8;
    /** Heads in most tests. */
    private static final int N_HEADS = 2;

    /**
     * Creates an attention layer named {@code "attn"} with the default sizes.
     *
     * @param seed seed for the weights
     * @return the layer
     */
    private static CausalSelfAttention attention(long seed) {
        return new CausalSelfAttention("attn", D_MODEL, N_HEADS, new Random(seed));
    }

    /**
     * Creates random input data, one row of {@link #D_MODEL} numbers per token.
     *
     * @param seqLen number of tokens
     * @param seed   seed for the numbers
     * @return the data, row by row
     */
    private static float[] randomRows(int seqLen, long seed) {
        Random random = new Random(seed);
        float[] data = new float[seqLen * D_MODEL];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) random.nextGaussian();
        }
        return data;
    }

    /**
     * Wraps data as a constant input of shape {@code [seqLen, D_MODEL]}.
     *
     * @param data the rows
     * @return the input
     */
    private static Variable input(float[] data) {
        return Variable.constant(FACTORY.create(data, new int[] {data.length / D_MODEL, D_MODEL}));
    }

    /**
     * Returns rows {@code [from, to)} of a {@code [rows, D_MODEL]} result.
     *
     * @param y    the result
     * @param from first row
     * @param to   one past the last row
     * @return those rows' numbers
     */
    private static float[] rows(Variable y, int from, int to) {
        return Arrays.copyOfRange(y.data().toArray(), from * D_MODEL, to * D_MODEL);
    }

    /** The output has one row per token and the same width as the input. */
    @Test
    void outputHasTheSameShapeAsTheInput() {
        Variable y = attention(1).forward(input(randomRows(5, 2)));

        assertArrayEquals(new int[] {5, D_MODEL}, y.shape());
    }

    /**
     * Changing the last token changes only the last output row: no earlier token
     * can see the future. This is the test that proves the mask works.
     */
    @Test
    void changingLaterTokenDoesNotChangeEarlierOutputs() {
        CausalSelfAttention attention = attention(3);
        float[] data = randomRows(5, 4);
        Variable before = attention.forward(input(data));

        float[] changed = data.clone();
        for (int col = 0; col < D_MODEL; col++) {
            changed[4 * D_MODEL + col] += 10f;
        }
        Variable after = attention.forward(input(changed));

        assertArrayEquals(rows(before, 0, 4), rows(after, 0, 4), 0f);
        assertFalse(Arrays.equals(rows(before, 4, 5), rows(after, 4, 5)),
                "the last row should change when its own token changes");
    }

    /** Changing an earlier token does change later outputs, so tokens really do look back. */
    @Test
    void changingAnEarlierTokenChangesLaterOutputs() {
        CausalSelfAttention attention = attention(5);
        float[] data = randomRows(4, 6);
        Variable before = attention.forward(input(data));

        float[] changed = data.clone();
        changed[0] += 10f;
        Variable after = attention.forward(input(changed));

        assertFalse(Arrays.equals(rows(before, 3, 4), rows(after, 3, 4)));
    }

    /**
     * The gradient of the first output row with respect to the input is zero for every
     * later token: the same promise as the test above, checked through autograd.
     */
    @Test
    void firstOutputHasNoGradientFromLaterTokens() {
        Variable x = Variable.parameter(FACTORY.create(randomRows(4, 7), new int[] {4, D_MODEL}));

        attention(8).forward(x).slice(0, 0, 1).sumAll().backward();

        float[] grad = x.grad().toArray();
        assertArrayEquals(new float[3 * D_MODEL], Arrays.copyOfRange(grad, D_MODEL, 4 * D_MODEL),
                0f);
        assertFalse(Arrays.equals(new float[D_MODEL], Arrays.copyOfRange(grad, 0, D_MODEL)),
                "the first token should affect its own output");
    }

    /**
     * With a single token, it can only attend to itself with weight 1, so the output is
     * just the value layer followed by the output layer.
     */
    @Test
    void singleTokenOutputIsItsValuePassedThroughTheOutputLayer() {
        CausalSelfAttention attention = attention(9);
        Map<String, Parameter> params = attention.namedParameters();
        Variable x = input(randomRows(1, 10));

        Variable expected = x.matmul(constant(params, "attn.v.weight"))
                .add(constant(params, "attn.v.bias"))
                .matmul(constant(params, "attn.out.weight"))
                .add(constant(params, "attn.out.bias"));

        assertArrayEquals(expected.data().toArray(), attention.forward(x).data().toArray(), EPS);
    }

    /** After a backward pass, every weight and bias has a gradient. */
    @Test
    void backwardReachesEveryParameter() {
        CausalSelfAttention attention = attention(11);

        attention.forward(input(randomRows(4, 12))).sumAll().backward();

        for (Map.Entry<String, Parameter> entry : attention.namedParameters().entrySet()) {
            assertNotNull(entry.getValue().grad(), entry.getKey() + " has no gradient");
        }
    }

    /** The parameters use the spec's names, in the order q, k, v, out. */
    @Test
    void namedParametersFollowTheSpec() {
        CausalSelfAttention attention =
                new CausalSelfAttention("blocks.0.attn", D_MODEL, N_HEADS, new Random(0));

        assertEquals(List.of(
                        "blocks.0.attn.q.weight", "blocks.0.attn.q.bias",
                        "blocks.0.attn.k.weight", "blocks.0.attn.k.bias",
                        "blocks.0.attn.v.weight", "blocks.0.attn.v.bias",
                        "blocks.0.attn.out.weight", "blocks.0.attn.out.bias"),
                List.copyOf(attention.namedParameters().keySet()));
    }

    /** Every weight matrix is {@code [modelDim, modelDim]} and every bias is {@code [modelDim]}. */
    @Test
    void parameterShapes() {
        for (Map.Entry<String, Parameter> entry : attention(0).namedParameters().entrySet()) {
            int[] expected = entry.getKey().endsWith(".weight")
                    ? new int[] {D_MODEL, D_MODEL}
                    : new int[] {D_MODEL};
            assertArrayEquals(expected, entry.getValue().value().shape(), entry.getKey());
        }
    }

    /** The same seed builds the same layer, so a run can be repeated exactly. */
    @Test
    void sameSeedGivesSameOutput() {
        Variable x = input(randomRows(3, 13));

        assertArrayEquals(attention(14).forward(x).data().toArray(),
                attention(14).forward(x).data().toArray(), 0f);
    }

    /** A head count that does not divide {@code modelDim} is rejected. */
    @Test
    void rejectsHeadsThatDoNotDivideModelDim() {
        assertThrows(IllegalArgumentException.class,
                () -> new CausalSelfAttention("attn", 8, 3, new Random(0)));
    }

    /** Zero heads is rejected. */
    @Test
    void rejectsZeroHeads() {
        assertThrows(IllegalArgumentException.class,
                () -> new CausalSelfAttention("attn", 8, 0, new Random(0)));
    }

    /** The mask is 0 on and below the diagonal and very negative above it. */
    @Test
    void causalMaskHidesOnlyTheFuture() {
        float[] mask = CausalSelfAttention.causalMask(3).data().toArray();

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float value = mask[i * 3 + j];
                if (j <= i) {
                    assertEquals(0f, value, "position (" + i + ", " + j + ") should be visible");
                } else {
                    assertEquals(-1e9f, value, "position (" + i + ", " + j + ") should be hidden");
                }
            }
        }
    }

    /**
     * Wraps a parameter's current value as a constant, to compute an expected result by hand.
     *
     * @param params the named parameters
     * @param name   which one
     * @return its value as a constant
     */
    private static Variable constant(Map<String, Parameter> params, String name) {
        Tensor value = params.get(name).value();
        return Variable.constant(value);
    }
}