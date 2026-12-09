package model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.CharTokenizer;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import torch.Tensor;
import torch.autograd.Variable;
import torch.optim.AdamW;
import torch.optim.Optimizer;

/** Tests for {@link TransformerModel}. */
class TransformerModelTest {

    /** Tolerance for comparing floats that went through different arithmetic. */
    private static final float EPS = 1e-5f;
    /** Columns per token. */
    private static final int D_MODEL = 16;
    /** Attention heads per block. */
    private static final int N_HEADS = 2;
    /** Width of each block's feed-forward hidden layer. */
    private static final int D_FF = 32;
    /** Longest input the test models accept. */
    private static final int CONTEXT = 8;
    /** The test vocabulary: a, b and c. */
    private static final CharTokenizer TOKENIZER = CharTokenizer.fromText("abc");
    /** Number of tokens in the test vocabulary. */
    private static final int VOCAB = 3;

    /**
     * Creates a transformer config with the test sizes.
     *
     * @param vocab   vocabulary size
     * @param numLayers number of blocks
     * @return the config
     */
    private static BasicModelConfig config(int vocab, int numLayers) {
        return new BasicModelConfig("transformer", vocab, CONTEXT, D_MODEL, numLayers, N_HEADS,
                D_FF, OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(),
                Optional.empty());
    }

    /**
     * Creates a test model over a, b and c.
     *
     * @param numLayers number of blocks
     * @param seed    seed for the weights
     * @return the model
     */
    private static TransformerModel model(int numLayers, long seed) {
        return new TransformerModel(config(VOCAB, numLayers), TOKENIZER, seed);
    }

    /**
     * Returns rows {@code [from, to)} of a {@code [rows, VOCAB]} result.
     *
     * @param y    the result
     * @param from first row
     * @param to   one past the last row
     * @return those rows' numbers
     */
    private static float[] rows(Variable y, int from, int to) {
        return Arrays.copyOfRange(y.data().toArray(), from * VOCAB, to * VOCAB);
    }

    /** The model gives one row of scores per input token, one score per vocabulary entry. */
    @Test
    void forwardGivesOneRowOfScoresPerToken() {
        Variable logits = model(2, 1).forward(new int[] {0, 1, 2, 1});

        assertArrayEquals(new int[] {4, VOCAB}, logits.shape());
    }

    /** A single token works, which is how generation starts. */
    @Test
    void forwardAcceptsSingleToken() {
        assertArrayEquals(new int[] {1, VOCAB}, model(1, 1).forward(new int[] {2}).shape());
    }

    /** The full context length is accepted, but one more token is rejected. */
    @Test
    void forwardRejectsMoreTokensThanTheContextLength() {
        TransformerModel model = model(1, 1);

        assertArrayEquals(new int[] {CONTEXT, VOCAB}, model.forward(new int[CONTEXT]).shape());
        assertThrows(IllegalArgumentException.class, () -> model.forward(new int[CONTEXT + 1]));
    }

    /** An empty input is rejected. */
    @Test
    void forwardRejectsNoTokens() {
        assertThrows(IllegalArgumentException.class, () -> model(1, 1).forward(new int[0]));
    }

    /**
     * The whole model cannot see the future: changing the last token leaves earlier scores
     * alone.
     */
    @Test
    void changingTheLastTokenDoesNotChangeEarlierScores() {
        TransformerModel model = model(2, 2);

        Variable before = model.forward(new int[] {0, 1, 2, 0, 1});
        Variable after = model.forward(new int[] {0, 1, 2, 0, 2});

        assertArrayEquals(rows(before, 0, 4), rows(after, 0, 4), 0f);
        assertFalse(Arrays.equals(rows(before, 4, 5), rows(after, 4, 5)));
    }

    /**
     * The same token at two different positions gets different scores, which shows the
     * position embedding is used.
     */
    @Test
    void positionChangesTheScores() {
        Variable logits = model(1, 3).forward(new int[] {0, 0});

        assertFalse(Arrays.equals(rows(logits, 0, 1), rows(logits, 1, 2)));
    }

    /** The parameters use the spec's names in the spec's order, with no bias on lm_head. */
    @Test
    void parameterNamesFollowTheSpec() {
        List<String> names = List.copyOf(model(2, 0).parameters().keySet());

        // 2 embeddings + 16 per block + 2 final layer norm + 1 lm_head weight.
        assertEquals(2 + 2 * 16 + 2 + 1, names.size());
        assertEquals(List.of("embed.token", "embed.position", "blocks.0.ln1.gamma"),
                names.subList(0, 3));
        assertEquals("blocks.1.ln1.gamma", names.get(2 + 16));
        assertEquals(List.of("ln_final.gamma", "ln_final.beta", "lm_head.weight"),
                names.subList(names.size() - 3, names.size()));
    }

    /** The embeddings and lm_head have the spec's shapes. */
    @Test
    void parameterShapesFollowTheSpec() {
        Map<String, Tensor> params = model(1, 0).parameters();

        assertArrayEquals(new int[] {VOCAB, D_MODEL}, params.get("embed.token").shape());
        assertArrayEquals(new int[] {CONTEXT, D_MODEL}, params.get("embed.position").shape());
        assertArrayEquals(new int[] {D_MODEL}, params.get("ln_final.gamma").shape());
        assertArrayEquals(new int[] {D_MODEL, VOCAB}, params.get("lm_head.weight").shape());
    }

    /** The optimizer gets every parameter that is saved, so nothing is left untrained. */
    @Test
    void trainableParametersMatchSavedParameters() {
        TransformerModel model = model(2, 0);

        assertEquals(model.parameters().size(), model.trainableParameters().size());
    }

    /** After a backward pass, every parameter has a gradient. */
    @Test
    void backwardReachesEveryParameter() {
        TransformerModel model = model(2, 4);

        Variable.crossEntropy(model.forward(new int[] {0, 1, 2, 1}),
                new int[] {1, 2, 1, 0}).backward();

        model.trainableParameters().forEach(p -> assertNotNull(p.grad()));
    }

    /** The same seed builds the same model. */
    @Test
    void sameSeedGivesSameScores() {
        int[] tokens = {0, 1, 2};

        assertArrayEquals(model(2, 5).forward(tokens).data().toArray(),
                model(2, 5).forward(tokens).data().toArray(), 0f);
    }

    /** Loading another model's weights makes this model give exactly the same scores. */
    @Test
    void loadParametersCopiesAnotherModel() {
        TransformerModel source = model(2, 6);
        TransformerModel target = model(2, 7);
        int[] tokens = {0, 2, 1, 1};

        target.loadParameters(source.parameters());

        assertArrayEquals(source.forward(tokens).data().toArray(),
                target.forward(tokens).data().toArray(), 0f);
    }

    /** A missing tensor is rejected with the spec's message, and the model is unchanged. */
    @Test
    void loadParametersRejectsMissingTensor() {
        TransformerModel model = model(1, 8);
        float[] before = model.forward(new int[] {0, 1}).data().toArray();
        LinkedHashMap<String, Tensor> params = model(1, 9).parameters();
        params.remove("blocks.0.ln2.beta");

        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> model.loadParameters(params));

        assertEquals("Missing tensor 'blocks.0.ln2.beta'", e.getMessage());
        assertArrayEquals(before, model.forward(new int[] {0, 1}).data().toArray(), 0f);
    }

    /** An extra tensor is rejected with the spec's message. */
    @Test
    void loadParametersRejectsAnUnexpectedTensor() {
        TransformerModel model = model(1, 8);
        LinkedHashMap<String, Tensor> params = model.parameters();
        params.put("foo", params.get("ln_final.beta"));

        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> model.loadParameters(params));

        assertEquals("Unexpected tensor 'foo'", e.getMessage());
    }

    /**
     * A tensor of the wrong shape is rejected with the spec's message, and the model is
     * unchanged.
     */
    @Test
    void loadParametersRejectsWrongShape() {
        TransformerModel small = model(1, 8);
        float[] before = small.forward(new int[] {0, 1}).data().toArray();
        TransformerModel bigger = new TransformerModel(config(4, 1), CharTokenizer.fromText("abcd"),
                8);

        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> small.loadParameters(bigger.parameters()));

        assertEquals("Shape mismatch for 'embed.token': file [4, 16], model [3, 16]",
                e.getMessage());
        assertArrayEquals(before, small.forward(new int[] {0, 1}).data().toArray(), 0f);
    }

    /** A bigram config is rejected. */
    @Test
    void rejectsOtherArchitectures() {
        assertThrows(IllegalArgumentException.class,
                () -> new TransformerModel(BasicModelConfig.bigram(VOCAB, CONTEXT), TOKENIZER, 0));
    }

    /** A tokenizer whose vocabulary does not match the config is rejected. */
    @Test
    void rejectsMismatchedTokenizer() {
        assertThrows(IllegalArgumentException.class,
                () -> new TransformerModel(config(VOCAB, 1), CharTokenizer.fromText("abcd"), 0));
    }

    /**
     * In "abcbabcb...", what follows "b" depends on the token before it: "ab" is followed by
     * "c" and "cb" by "a". A bigram only sees the "b", so its loss can't go below about 0.35.
     * The transformer can look back, so it learns the pattern almost perfectly.
     */
    @Test
    void learnsPatternBigramCannot() {
        TransformerModel model = model(1, 10);
        Optimizer optimizer = new AdamW(model.trainableParameters(), 1e-2f, 0f);
        int[] inputs = TOKENIZER.encode("abcbabcb");
        int[] targets = TOKENIZER.encode("bcbabcba");

        float loss = Float.NaN;
        for (int step = 0; step < 300; step++) {
            Variable lossVar = Variable.crossEntropy(model.forward(inputs), targets);
            optimizer.zeroGrad();
            lossVar.backward();
            optimizer.step();
            loss = lossVar.item();
        }

        assertTrue(loss < 0.05f, "loss after training was " + loss);
    }
}