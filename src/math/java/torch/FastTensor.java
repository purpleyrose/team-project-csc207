package torch;

import java.util.Arrays;

/**
 * A {@link Tensor} that speeds up the operations that dominate training time,
 * and otherwise behaves exactly like {@link NaiveTensor}.
 *
 * <p>Every result is a {@code FastTensor}, because it overrides
 * {@link NaiveTensor#create(float[], int[])}. Optimized: {@link #matmul(Tensor)},
 * matrix {@link #transpose(int, int)}, and the element-wise {@link #add(Tensor)},
 * {@link #sub(Tensor)}, {@link #mul(Tensor)} and {@link #div(Tensor)} for the
 * broadcasting patterns a transformer uses. Further optimizations should override
 * single methods here without changing their results.</p>
 */
public class FastTensor extends NaiveTensor {

    /**
     * Creates a tensor from row-major data and a shape. Both arrays are copied.
     *
     * @param data  the elements in row-major order
     * @param shape the size of each dimension
     * @throws IllegalArgumentException if {@code data.length} does not equal the
     *                                  product of the dimensions in {@code shape}
     */
    public FastTensor(float[] data, int[] shape) {
        super(data, shape, true);
    }

    /**
     * Creates a tensor that takes ownership of {@code data} without copying it.
     *
     * @param data     the elements in row-major order
     * @param shape    the size of each dimension
     * @param copyData whether to copy {@code data}
     */
    private FastTensor(float[] data, int[] shape, boolean copyData) {
        super(data, shape, copyData);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected Tensor create(float[] data, int[] shape) {
        return new FastTensor(data, shape, false);
    }

    /**
     * {@inheritDoc}
     *
     * <p>Reads both operands as flat arrays and loops in i-k-j order. The
     * innermost loop then walks one row of {@code other} and one row of the
     * result left to right, which uses the CPU cache far better than the
     * column-wise reads of the i-j-k order. Each output element still adds
     * its products in increasing {@code k}, so results are identical to
     * {@link NaiveTensor#matmul(Tensor)}.</p>
     */
    @Override
    public Tensor matmul(Tensor other) {
        int[] a = shape();
        int[] b = other.shape();
        checkMatmulShapes(a, b);

        float[] left = rawData();
        float[] right = other instanceof NaiveTensor
                ? ((NaiveTensor) other).rawData()
                : other.toArray();
        int rows = a[0];
        int inner = a[1];
        int cols = b[1];
        float[] result = new float[rows * cols];

        for (int i = 0; i < rows; i++) {
            int outRow = i * cols;
            for (int k = 0; k < inner; k++) {
                float aik = left[i * inner + k];
                int rightRow = k * cols;
                for (int j = 0; j < cols; j++) {
                    result[outRow + j] += aik * right[rightRow + j];
                }
            }
        }
        return create(result, new int[] {rows, cols});
    }

    /**
     * {@inheritDoc}
     *
     * <p>Swapping the two dimensions of a matrix, which matrix multiplication's
     * backward pass does constantly, is a plain two-level loop here. Other cases
     * use the general {@link NaiveTensor} code. Only values are moved, so the
     * results are identical.</p>
     */
    @Override
    public Tensor transpose(int dim0, int dim1) {
        int[] shape = shape();
        boolean swapsMatrix = shape.length == 2
                && ((dim0 == 0 && dim1 == 1) || (dim0 == 1 && dim1 == 0));
        if (!swapsMatrix) {
            return super.transpose(dim0, dim1);
        }
        int rows = shape[0];
        int cols = shape[1];
        float[] in = rawData();
        float[] out = new float[in.length];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                out[j * rows + i] = in[i * cols + j];
            }
        }
        return create(out, new int[] {cols, rows});
    }

    // ------------------------------------------------------------- element-wise

    /** Operation codes for {@link #fastBroadcast(Tensor, int)}. */
    private static final int ADD = 0;
    /** Subtraction. */
    private static final int SUB = 1;
    /** Multiplication. */
    private static final int MUL = 2;
    /** Division. */
    private static final int DIV = 3;

    /**
     * {@inheritDoc}
     *
     * <p>Common broadcasting patterns run as one flat loop; see
     * {@link #fastBroadcast(Tensor, int)}.</p>
     */
    @Override
    public Tensor add(Tensor other) {
        Tensor fast = fastBroadcast(other, ADD);
        return fast != null ? fast : super.add(other);
    }

    /**
     * {@inheritDoc}
     *
     * <p>Common broadcasting patterns run as one flat loop; see
     * {@link #fastBroadcast(Tensor, int)}.</p>
     */
    @Override
    public Tensor sub(Tensor other) {
        Tensor fast = fastBroadcast(other, SUB);
        return fast != null ? fast : super.sub(other);
    }

    /**
     * {@inheritDoc}
     *
     * <p>Common broadcasting patterns run as one flat loop; see
     * {@link #fastBroadcast(Tensor, int)}.</p>
     */
    @Override
    public Tensor mul(Tensor other) {
        Tensor fast = fastBroadcast(other, MUL);
        return fast != null ? fast : super.mul(other);
    }

    /**
     * {@inheritDoc}
     *
     * <p>Common broadcasting patterns run as one flat loop; see
     * {@link #fastBroadcast(Tensor, int)}.</p>
     */
    @Override
    public Tensor div(Tensor other) {
        Tensor fast = fastBroadcast(other, DIV);
        return fast != null ? fast : super.div(other);
    }

    /**
     * Runs an element-wise operation as a single loop over flat arrays when the
     * shapes match one of these patterns, and returns {@code null} otherwise so the
     * caller falls back to the general {@link NaiveTensor} code:
     * <ul>
     *   <li>the same shape, such as a residual connection;</li>
     *   <li>one side has a single element;</li>
     *   <li>one side's shape is the end of the other's, such as {@code [rows, cols]}
     *       and a bias of {@code [cols]};</li>
     *   <li>the same shape except that one side's last dimension is 1, such as
     *       {@code [rows, cols]} and per-row statistics of {@code [rows, 1]}.</li>
     * </ul>
     * Every output element is computed from the same two inputs with the same
     * operation as the general code, so the results are identical.
     *
     * @param other the right-hand operand
     * @param op    {@link #ADD}, {@link #SUB}, {@link #MUL} or {@link #DIV}
     * @return the result, or {@code null} if no fast pattern applies
     */
    private Tensor fastBroadcast(Tensor other, int op) {
        if (!(other instanceof NaiveTensor)) {
            return null;
        }
        float[] x = rawData();
        float[] y = ((NaiveTensor) other).rawData();
        int[] a = shape();
        int[] b = other.shape();

        if (Arrays.equals(a, b)) {
            float[] out = new float[x.length];
            for (int i = 0; i < out.length; i++) {
                out[i] = apply(op, x[i], y[i]);
            }
            return create(out, a.clone());
        }
        if (y.length == 1 && b.length <= a.length) {
            float scalar = y[0];
            float[] out = new float[x.length];
            for (int i = 0; i < out.length; i++) {
                out[i] = apply(op, x[i], scalar);
            }
            return create(out, a.clone());
        }
        if (isSuffix(b, a)) {
            int period = y.length;
            float[] out = new float[x.length];
            for (int i = 0; i < out.length; i++) {
                out[i] = apply(op, x[i], y[i % period]);
            }
            return create(out, a.clone());
        }
        if (isSuffix(a, b)) {
            int period = x.length;
            float[] out = new float[y.length];
            for (int i = 0; i < out.length; i++) {
                out[i] = apply(op, x[i % period], y[i]);
            }
            return create(out, b.clone());
        }
        if (lastDimIsOneOtherwiseEqual(b, a)) {
            int width = a[a.length - 1];
            float[] out = new float[x.length];
            for (int i = 0; i < out.length; i++) {
                out[i] = apply(op, x[i], y[i / width]);
            }
            return create(out, a.clone());
        }
        if (lastDimIsOneOtherwiseEqual(a, b)) {
            int width = b[b.length - 1];
            float[] out = new float[y.length];
            for (int i = 0; i < out.length; i++) {
                out[i] = apply(op, x[i / width], y[i]);
            }
            return create(out, b.clone());
        }
        return null;
    }

    /**
     * Applies one of the four element-wise operations.
     *
     * @param op {@link #ADD}, {@link #SUB}, {@link #MUL} or {@link #DIV}
     * @param x  the left value
     * @param y  the right value
     * @return the result
     */
    private static float apply(int op, float x, float y) {
        switch (op) {
            case ADD:
                return x + y;
            case SUB:
                return x - y;
            case MUL:
                return x * y;
            default:
                return x / y;
        }
    }

    /**
     * Checks whether {@code small}, ignoring leading 1s, equals the last dimensions of
     * {@code big}, so {@code small} repeats along {@code big}'s leading dimensions.
     *
     * @param small the shape that may repeat
     * @param big   the larger shape
     * @return whether {@code small} is a suffix of {@code big}
     */
    private static boolean isSuffix(int[] small, int[] big) {
        int start = 0;
        while (start < small.length && small[start] == 1) {
            start++;
        }
        int length = small.length - start;
        if (length == 0 || length > big.length || small.length > big.length) {
            return false;
        }
        for (int i = 0; i < length; i++) {
            if (small[start + i] != big[big.length - length + i]) {
                return false;
            }
        }
        return true;
    }

    /**
     * Checks whether {@code column} has the same shape as {@code full} except for a
     * last dimension of 1, so each of its values applies to one whole row of {@code full}.
     *
     * @param column the shape ending in 1
     * @param full   the full shape
     * @return whether the pattern matches
     */
    private static boolean lastDimIsOneOtherwiseEqual(int[] column, int[] full) {
        if (column.length != full.length || column[column.length - 1] != 1) {
            return false;
        }
        for (int i = 0; i < full.length - 1; i++) {
            if (column[i] != full[i]) {
                return false;
            }
        }
        return true;
    }
}