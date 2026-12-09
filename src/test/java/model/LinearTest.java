package model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import torch.FastTensorFactory;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

/** Unit tests for {@link Linear}. */
class LinearTest {

    private static final TensorFactory F = new FastTensorFactory();
    private static final float EPS = 1e-5f;

    private static Linear layer(boolean hasBias) {
        return new Linear("fc", 2, 3, hasBias, new Random(0));
    }

    private static Parameter weight(Linear l) {
        return l.namedParameters().get("fc.weight");
    }

    private static Parameter bias(Linear l) {
        return l.namedParameters().get("fc.bias");
    }

    /** A constant input of the given shape. */
    private static Variable input(float[] data, int... shape) {
        return Variable.constant(F.create(data, shape));
    }

    // ---------------------------------------------------------------------
    // Construction and initialization
    // ---------------------------------------------------------------------

    @Test
    void weightHasShapeInFeaturesByOutFeatures() {
        assertArrayEquals(new int[] {2, 3}, weight(layer(true)).value().shape());
    }

    @Test
    void biasHasShapeOutFeaturesAndStartsAtZero() {
        Parameter b = bias(layer(true));

        assertArrayEquals(new int[] {3}, b.value().shape());
        assertArrayEquals(new float[] {0, 0, 0}, b.value().toArray(), 0f);
    }

    @Test
    void sameSeedGivesSameWeights() {
        float[] a = weight(new Linear("fc", 4, 5, true, new Random(7))).value().toArray();
        float[] b = weight(new Linear("fc", 4, 5, true, new Random(7))).value().toArray();

        assertArrayEquals(a, b, 0f);
    }

    @Test
    void differentSeedsGiveDifferentWeights() {
        float[] a = weight(new Linear("fc", 4, 5, true, new Random(1))).value().toArray();
        float[] b = weight(new Linear("fc", 4, 5, true, new Random(2))).value().toArray();

        assertFalse(java.util.Arrays.equals(a, b));
    }

    @Test
    void weightsAreSmallGaussianWithStdAroundPointZeroTwo() {
        // 10,000 samples: the sample mean and std land very close to 0 and 0.02.
        float[] w = weight(new Linear("fc", 100, 100, false, new Random(123))).value().toArray();

        double mean = 0;
        for (float v : w) {
            mean += v;
        }
        mean /= w.length;
        double var = 0;
        for (float v : w) {
            var += (v - mean) * (v - mean);
        }
        double std = Math.sqrt(var / w.length);

        assertEquals(0.0, mean, 0.002);
        assertEquals(0.02, std, 0.002);
        assertTrue(java.util.stream.IntStream.range(0, w.length).anyMatch(i -> w[i] != 0f),
                "weights should not all be zero");
    }

    // ---------------------------------------------------------------------
    // forward
    // ---------------------------------------------------------------------

    @Test
    void forwardComputesInputTimesWeightPlusBias() {
        Linear l = layer(true);
        weight(l).set(F.create(new float[] {1, 2, 3, 4, 5, 6}, new int[] {2, 3}));
        bias(l).set(F.create(new float[] {10, 20, 30}, new int[] {3}));

        // [1, 1] @ W = [5, 7, 9]; [2, 0] @ W = [2, 4, 6]; then + bias
        Variable y = l.forward(input(new float[] {1, 1, 2, 0}, 2, 2));

        assertArrayEquals(new int[] {2, 3}, y.shape());
        assertArrayEquals(new float[] {15, 27, 39, 12, 24, 36}, y.data().toArray(), EPS);
    }

    @Test
    void forwardWithoutBiasIsJustTheMatmul() {
        Linear l = layer(false);
        weight(l).set(F.create(new float[] {1, 2, 3, 4, 5, 6}, new int[] {2, 3}));

        Variable y = l.forward(input(new float[] {1, 1, 2, 0}, 2, 2));

        assertArrayEquals(new float[] {5, 7, 9, 2, 4, 6}, y.data().toArray(), EPS);
    }

    @Test
    void freshLayerWithZeroInputOutputsZeros() {
        Variable y = layer(true).forward(input(new float[8], 4, 2));

        assertArrayEquals(new int[] {4, 3}, y.shape());
        assertArrayEquals(new float[12], y.data().toArray(), 0f);
    }

    @Test
    void forwardWorksForBatchOfOne() {
        Linear l = layer(true);
        weight(l).set(F.create(new float[] {1, 0, -1, 0, 1, 2}, new int[] {2, 3}));

        Variable y = l.forward(input(new float[] {3, 4}, 1, 2));

        assertArrayEquals(new int[] {1, 3}, y.shape());
        assertArrayEquals(new float[] {3, 4, 5}, y.data().toArray(), EPS);
    }

    @Test
    void forwardUsesTheCurrentParameterValueAfterSet() {
        Linear l = layer(false);
        Variable x = input(new float[] {1, 1}, 1, 2);
        weight(l).set(F.create(new float[] {1, 1, 1, 1, 1, 1}, new int[] {2, 3}));
        float[] before = l.forward(x).data().toArray();

        weight(l).set(F.create(new float[] {2, 2, 2, 2, 2, 2}, new int[] {2, 3}));
        float[] after = l.forward(x).data().toArray();

        assertArrayEquals(new float[] {2, 2, 2}, before, EPS);
        assertArrayEquals(new float[] {4, 4, 4}, after, EPS);
    }

    @Test
    void forwardRejectsInputWithWrongFeatureCount() {
        // Layer expects 2 input features; give it 3.
        assertThrows(RuntimeException.class,
                () -> layer(true).forward(input(new float[6], 2, 3)));
    }

    // ---------------------------------------------------------------------
    // Gradients
    // ---------------------------------------------------------------------

    @Test
    void backwardGivesExpectedWeightAndBiasGradients() {
        Linear l = layer(true);
        // Input rows [1, 2] and [3, 4]; loss = sum of all outputs.
        l.forward(input(new float[] {1, 2, 3, 4}, 2, 2)).sumAll().backward();

        // dLoss/dW = x^T @ ones(2, 3): row 0 = 1 + 3 = 4, row 1 = 2 + 4 = 6.
        assertArrayEquals(new float[] {4, 4, 4, 6, 6, 6}, weight(l).grad().toArray(), EPS);
        // dLoss/db = column sums of ones(2, 3) = batch size.
        assertArrayEquals(new int[] {3}, bias(l).grad().shape());
        assertArrayEquals(new float[] {2, 2, 2}, bias(l).grad().toArray(), EPS);
    }

    @Test
    void backwardWithoutBiasStillGivesWeightGradient() {
        Linear l = layer(false);
        l.forward(input(new float[] {1, 2, 3, 4}, 2, 2)).sumAll().backward();

        assertArrayEquals(new float[] {4, 4, 4, 6, 6, 6}, weight(l).grad().toArray(), EPS);
    }

    // ---------------------------------------------------------------------
    // namedParameters
    // ---------------------------------------------------------------------

    @Test
    void namedParametersListsWeightThenBias() {
        Map<String, Parameter> params = layer(true).namedParameters();

        assertEquals(List.of("fc.weight", "fc.bias"), List.copyOf(params.keySet()));
    }

    @Test
    void namedParametersHasOnlyWeightWithoutBias() {
        Map<String, Parameter> params = layer(false).namedParameters();

        assertEquals(List.of("fc.weight"), List.copyOf(params.keySet()));
        assertNull(params.get("fc.bias"));
    }

    @Test
    void namedParametersUsesTheLayerNameAsPrefix() {
        Map<String, Parameter> params =
                new Linear("blocks.0.attn.proj", 2, 2, true, new Random(0)).namedParameters();

        assertEquals(List.of("blocks.0.attn.proj.weight", "blocks.0.attn.proj.bias"),
                List.copyOf(params.keySet()));
    }

    @Test
    void namedParametersReturnsTheSameParameterObjectsEveryCall() {
        // The optimizer updates these in place, so they must be the layer's real parameters.
        Linear l = layer(true);

        assertSame(weight(l), weight(l));
        assertSame(bias(l), bias(l));
    }

    @Test
    void changingTheReturnedMapDoesNotAffectTheLayer() {
        Linear l = layer(true);
        l.namedParameters().clear();

        assertEquals(2, l.namedParameters().size());
    }
}
