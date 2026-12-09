package torch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import java.util.function.BinaryOperator;
import org.junit.jupiter.api.Test;

/**
 * Checks that {@link FastTensor}'s fast paths for element-wise operations and
 * transpose give exactly the same results as the general {@link NaiveTensor} code.
 */
class FastTensorBroadcastTest {

    /** Shape pairs that hit each fast path, plus some that must fall back. */
    private static final int[][][] SHAPE_PAIRS = {
            {{3, 4}, {3, 4}},         // same shape
            {{2, 3, 4}, {2, 3, 4}},
            {{3, 4}, {1}},            // one side is a single element
            {{3, 4}, {4}},            // bias: the end of the other shape
            {{2, 3, 4}, {3, 4}},
            {{3, 4}, {1, 4}},
            {{4}, {3, 4}},            // the same, the other way round
            {{1, 4}, {3, 4}},
            {{3, 4}, {3, 1}},         // per-row values: last dimension 1
            {{2, 3, 4}, {2, 3, 1}},
            {{3, 1}, {3, 4}},
            {{3, 1}, {1, 4}},         // general broadcasting: must fall back
            {{2, 1, 4}, {3, 1}},
            {{4}, {1, 1, 4}},
    };

    /**
     * Creates the same random data as a fast and a naive tensor.
     *
     * @param shape  the shape
     * @param random the source of numbers
     * @return the fast tensor, then the naive one
     */
    private static Tensor[] pair(int[] shape, Random random) {
        int size = 1;
        for (int d : shape) {
            size *= d;
        }
        float[] data = new float[size];
        for (int i = 0; i < size; i++) {
            // Keep values away from 0 so division is well behaved.
            data[i] = (float) (random.nextGaussian() + (random.nextBoolean() ? 2 : -2));
        }
        return new Tensor[] {new FastTensor(data, shape), new NaiveTensor(data, shape)};
    }

    /**
     * Checks one operation on every shape pair.
     *
     * @param op the operation, given the left and right operand
     */
    private static void checkAllShapes(BinaryOperator<Tensor> op) {
        Random random = new Random(42);
        for (int[][] shapes : SHAPE_PAIRS) {
            Tensor[] left = pair(shapes[0], random);
            Tensor[] right = pair(shapes[1], random);

            Tensor fast = op.apply(left[0], right[0]);
            Tensor naive = op.apply(left[1], right[1]);

            assertTrue(fast instanceof FastTensor, "results stay fast");
            assertArrayEquals(naive.shape(), fast.shape());
            assertArrayEquals(naive.toArray(), fast.toArray(), 0f);
        }
    }

    /** Addition matches the general code exactly. */
    @Test
    void addMatchesNaive() {
        checkAllShapes(Tensor::add);
    }

    /** Subtraction matches the general code exactly. */
    @Test
    void subMatchesNaive() {
        checkAllShapes(Tensor::sub);
    }

    /** Multiplication matches the general code exactly. */
    @Test
    void mulMatchesNaive() {
        checkAllShapes(Tensor::mul);
    }

    /** Division matches the general code exactly. */
    @Test
    void divMatchesNaive() {
        checkAllShapes(Tensor::div);
    }

    /** Shapes that can't broadcast are still rejected. */
    @Test
    void incompatibleShapesAreStillRejected() {
        Tensor a = new FastTensor(new float[6], new int[] {2, 3});
        Tensor b = new FastTensor(new float[4], new int[] {4});

        assertThrows(IllegalArgumentException.class, () -> a.add(b));
    }

    /** The inputs are not changed. */
    @Test
    void inputsAreUnchanged() {
        Tensor a = new FastTensor(new float[] {1, 2, 3, 4}, new int[] {2, 2});
        Tensor b = new FastTensor(new float[] {10, 20}, new int[] {2});

        a.add(b);

        assertArrayEquals(new float[] {1, 2, 3, 4}, a.toArray(), 0f);
        assertArrayEquals(new float[] {10, 20}, b.toArray(), 0f);
    }

    /** Transposing a matrix matches the general code, in both argument orders. */
    @Test
    void matrixTransposeMatchesNaive() {
        Tensor[] t = pair(new int[] {3, 5}, new Random(7));

        assertArrayEquals(t[1].transpose(0, 1).shape(), t[0].transpose(0, 1).shape());
        assertArrayEquals(t[1].transpose(0, 1).toArray(), t[0].transpose(0, 1).toArray(), 0f);
        assertArrayEquals(t[1].transpose(1, 0).toArray(), t[0].transpose(1, 0).toArray(), 0f);
    }

    /** Transposing other ranks still works through the general code. */
    @Test
    void otherTransposesMatchNaive() {
        Tensor[] t = pair(new int[] {2, 3, 4}, new Random(8));

        assertArrayEquals(t[1].transpose(0, 2).toArray(), t[0].transpose(0, 2).toArray(), 0f);
        assertArrayEquals(t[1].transpose(1, 2).shape(), t[0].transpose(1, 2).shape());
    }
}