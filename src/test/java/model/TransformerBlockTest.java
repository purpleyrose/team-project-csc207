package model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import torch.FastTensorFactory;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

/** Tests for {@link TransformerBlock}. */
class TransformerBlockTest {

    /** Creates test tensors. */
    private static final TensorFactory FACTORY = new FastTensorFactory();
    /** Tolerance for comparing floats that went through different arithmetic. */
    private static final float EPS = 1e-5f;
    /** Columns per token. */
    private static final int D_MODEL = 8;
    /** Attention heads. */
    private static final int N_HEADS = 2;
    /** Width of the feed-forward hidden layer. */
    private static final int D_FF = 32;

    /**
     * Creates a block named {@code "blocks.0"} with the test sizes.
     *
     * @param seed seed for the weights
     * @return the block
     */
    private static TransformerBlock block(long seed) {
        return new TransformerBlock("blocks.0", D_MODEL, N_HEADS, D_FF, new Random(seed));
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

    /**
     * Sets a parameter to all zeros, keeping its shape.
     *
     * @param params the named parameters
     * @param name   which one
     */
    private static void zero(Map<String, Parameter> params, String name) {
        Parameter parameter = params.get(name);
        parameter.set(FACTORY.zeros(parameter.value().shape()));
    }

    /** The output has one row per token and the same width as the input. */
    @Test
    void outputHasTheSameShapeAsTheInput() {
        Variable y = block(1).forward(input(randomRows(5, 2)));

        assertArrayEquals(new int[] {5, D_MODEL}, y.shape());
    }

    /**
     * When the attention and feed-forward outputs are switched off (their last layers
     * set to zero), the block returns its input unchanged. That proves both residual
     * connections add the original rows back.
     */
    @Test
    void blockIsTheIdentityWhenBothSublayersOutputZero() {
        TransformerBlock block = block(3);
        Map<String, Parameter> params = block.namedParameters();
        zero(params, "blocks.0.attn.out.weight");
        zero(params, "blocks.0.attn.out.bias");
        zero(params, "blocks.0.ff.out.weight");
        zero(params, "blocks.0.ff.out.bias");
        float[] data = randomRows(4, 4);

        Variable y = block.forward(input(data));

        assertArrayEquals(data, y.data().toArray(), EPS);
    }

    /** The block still cannot see the future: changing the last token leaves earlier rows alone. */
    @Test
    void changingLaterTokenDoesNotChangeEarlierOutputs() {
        TransformerBlock block = block(5);
        float[] data = randomRows(5, 6);
        Variable before = block.forward(input(data));

        float[] changed = data.clone();
        for (int col = 0; col < D_MODEL; col++) {
            changed[4 * D_MODEL + col] += 10f;
        }
        Variable after = block.forward(input(changed));

        assertArrayEquals(rows(before, 0, 4), rows(after, 0, 4), 0f);
        assertFalse(Arrays.equals(rows(before, 4, 5), rows(after, 4, 5)));
    }

    /** The parameters use the spec's names, in the spec's order. */
    @Test
    void namedParametersFollowTheSpec() {
        List<String> expected = new ArrayList<>(List.of(
                "blocks.0.ln1.gamma", "blocks.0.ln1.beta",
                "blocks.0.attn.q.weight", "blocks.0.attn.q.bias",
                "blocks.0.attn.k.weight", "blocks.0.attn.k.bias",
                "blocks.0.attn.v.weight", "blocks.0.attn.v.bias",
                "blocks.0.attn.out.weight", "blocks.0.attn.out.bias",
                "blocks.0.ln2.gamma", "blocks.0.ln2.beta",
                "blocks.0.ff.in.weight", "blocks.0.ff.in.bias",
                "blocks.0.ff.out.weight", "blocks.0.ff.out.bias"));

        assertEquals(expected, List.copyOf(block(0).namedParameters().keySet()));
    }

    /** Each parameter has the shape the spec gives it. */
    @Test
    void parameterShapesFollowTheSpec() {
        Map<String, Parameter> params = block(0).namedParameters();

        assertArrayEquals(new int[] {D_MODEL}, params.get("blocks.0.ln1.gamma").value().shape());
        assertArrayEquals(new int[] {D_MODEL}, params.get("blocks.0.ln2.beta").value().shape());
        assertArrayEquals(new int[] {D_MODEL, D_FF},
                params.get("blocks.0.ff.in.weight").value().shape());
        assertArrayEquals(new int[] {D_FF}, params.get("blocks.0.ff.in.bias").value().shape());
        assertArrayEquals(new int[] {D_FF, D_MODEL},
                params.get("blocks.0.ff.out.weight").value().shape());
        assertArrayEquals(new int[] {D_MODEL}, params.get("blocks.0.ff.out.bias").value().shape());
    }

    /** Layer norm scales start at 1 and shifts at 0, so the norms start as plain normalisation. */
    @Test
    void layerNormsStartAsOnesAndZeros() {
        Map<String, Parameter> params = block(0).namedParameters();
        float[] ones = new float[D_MODEL];
        Arrays.fill(ones, 1f);

        assertArrayEquals(ones, params.get("blocks.0.ln1.gamma").value().toArray(), 0f);
        assertArrayEquals(new float[D_MODEL], params.get("blocks.0.ln1.beta").value().toArray(),
                0f);
        assertArrayEquals(ones, params.get("blocks.0.ln2.gamma").value().toArray(), 0f);
        assertArrayEquals(new float[D_MODEL], params.get("blocks.0.ln2.beta").value().toArray(),
                0f);
    }

    /** After a backward pass, every one of the 16 parameters has a gradient. */
    @Test
    void backwardReachesEveryParameter() {
        TransformerBlock block = block(7);

        block.forward(input(randomRows(4, 8))).sumAll().backward();

        for (Map.Entry<String, Parameter> entry : block.namedParameters().entrySet()) {
            assertNotNull(entry.getValue().grad(), entry.getKey() + " has no gradient");
        }
    }

    /** The same seed builds the same block, so a run can be repeated exactly. */
    @Test
    void sameSeedGivesSameOutput() {
        Variable x = input(randomRows(3, 9));

        assertArrayEquals(block(10).forward(x).data().toArray(),
                block(10).forward(x).data().toArray(), 0f);
    }

    /** A head count that does not divide {@code modelDim} is rejected. */
    @Test
    void rejectsHeadsThatDoNotDivideModelDim() {
        assertThrows(IllegalArgumentException.class,
                () -> new TransformerBlock("blocks.0", 8, 3, 32, new Random(0)));
    }
}