package torch.autograd;

import java.util.Arrays;
import torch.FastTensorFactory;
import torch.Tensor;
import torch.TensorFactory;

/** Tensor helpers that the {@link Tensor} interface does not provide. */
final class Tensors {

    /** Creates the joined tensors. */
    private static final TensorFactory FACTORY = new FastTensorFactory();

    private Tensors() {
    }

    /**
     * Joins tensors along one dimension.
     *
     * @param dim   the dimension to join along
     * @param parts the tensors, in order; all other dimensions must match
     * @return the joined tensor
     * @throws IllegalArgumentException if there are no parts or the shapes do not line up
     */
    static Tensor concat(int dim, Tensor... parts) {
        if (parts.length == 0) {
            throw new IllegalArgumentException("concat needs at least one tensor.");
        }
        int[] first = parts[0].shape();
        if (dim < 0 || dim >= first.length) {
            throw new IllegalArgumentException("Dimension " + dim + " is out of range for shape "
                    + Arrays.toString(first) + ".");
        }
        int total = 0;
        for (Tensor p : parts) {
            int[] s = p.shape();
            if (s.length != first.length) {
                throw new IllegalArgumentException("concat needs tensors of the same rank.");
            }
            for (int i = 0; i < s.length; i++) {
                if (i != dim && s[i] != first[i]) {
                    throw new IllegalArgumentException("Cannot concat shapes "
                            + Arrays.toString(first) + " and " + Arrays.toString(s)
                            + " along dimension " + dim + ".");
                }
            }
            total += s[dim];
        }
        int[] outShape = first.clone();
        outShape[dim] = total;

        // Treat each tensor as [outer, dimSize * inner] and copy block by block.
        int outer = 1;
        for (int i = 0; i < dim; i++) {
            outer *= first[i];
        }
        int inner = 1;
        for (int i = dim + 1; i < first.length; i++) {
            inner *= first[i];
        }
        float[] out = new float[outer * total * inner];
        int offset = 0;
        for (Tensor p : parts) {
            float[] src = p.toArray();
            int block = p.shape()[dim] * inner;
            for (int o = 0; o < outer; o++) {
                System.arraycopy(src, o * block, out, o * total * inner + offset, block);
            }
            offset += block;
        }
        return FACTORY.create(out, outShape);
    }
}
