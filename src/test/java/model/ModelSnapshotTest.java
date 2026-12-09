package model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import entities.CharTokenizer;
import java.util.List;
import org.junit.jupiter.api.Test;
import torch.Tensor;
import torch.autograd.Variable;
import torch.optim.AdamW;
import torch.optim.Optimizer;

/** Tests for {@link ModelSnapshot} and the snapshot methods of {@link TrainableModel}. */
class ModelSnapshotTest {

    /** The test vocabulary: a, b and c. */
    private static final CharTokenizer TOKENIZER = CharTokenizer.fromText("abc");
    /** The tokens every test runs the model on. */
    private static final int[] TOKENS = {0, 1, 2, 1};

    /**
     * Creates a small transformer over a, b and c.
     *
     * @param seed seed for the weights
     * @return the model
     */
    private static TransformerModel model(long seed) {
        return new TransformerModel(BasicModelConfig.transformer(3, 4, 8, 1, 2, 16), TOKENIZER,
                seed);
    }

    /**
     * Returns the model's scores for {@link #TOKENS}.
     *
     * @param model the model
     * @return the scores, row by row
     */
    private static float[] scores(TrainableModel model) {
        return model.forward(TOKENS).data().toArray();
    }

    /**
     * Trains the model for a few steps, so its weights change.
     *
     * @param model the model
     */
    private static void trainBriefly(TrainableModel model) {
        Optimizer optimizer = new AdamW(model.trainableParameters(), 5e-2f, 0f);
        int[] targets = {1, 2, 1, 0};
        for (int step = 0; step < 5; step++) {
            Variable loss = Variable.crossEntropy(model.forward(TOKENS), targets);
            optimizer.zeroGrad();
            loss.backward();
            optimizer.step();
        }
    }

    /** Restoring a snapshot after more training brings back exactly the saved weights. */
    @Test
    void restoreBringsBackTheSavedWeights() {
        TransformerModel model = model(1);
        float[] before = scores(model);
        ModelSnapshot snapshot = model.saveSnapshot();

        trainBriefly(model);
        assertFalse(java.util.Arrays.equals(before, scores(model)),
                "training should change the weights");

        model.restoreSnapshot(snapshot);
        assertArrayEquals(before, scores(model), 0f);
    }

    /** Training after a snapshot is taken doesn't change what the snapshot holds. */
    @Test
    void laterTrainingDoesNotChangeTheSnapshot() {
        TransformerModel model = model(2);
        ModelSnapshot snapshot = model.saveSnapshot();
        List<float[]> saved = snapshot.parameters().values().stream().map(Tensor::toArray).toList();

        trainBriefly(model);

        List<float[]> after = snapshot.parameters().values().stream().map(Tensor::toArray).toList();
        for (int i = 0; i < saved.size(); i++) {
            assertArrayEquals(saved.get(i), after.get(i), 0f);
        }
    }

    /** A snapshot can be restored more than once. */
    @Test
    void snapshotCanBeRestoredTwice() {
        TransformerModel model = model(3);
        final float[] before = scores(model);
        ModelSnapshot snapshot = model.saveSnapshot();

        trainBriefly(model);
        model.restoreSnapshot(snapshot);
        trainBriefly(model);
        model.restoreSnapshot(snapshot);

        assertArrayEquals(before, scores(model), 0f);
    }

    /** A snapshot holds every parameter the model saves, in the model's order. */
    @Test
    void holdsEveryParameterInOrder() {
        TransformerModel model = model(4);

        assertEquals(List.copyOf(model.parameters().keySet()),
                List.copyOf(model.saveSnapshot().parameters().keySet()));
    }

    /** The weights inside a snapshot can't be replaced. */
    @Test
    void contentsCannotBeChanged() {
        ModelSnapshot snapshot = model(5).saveSnapshot();

        assertThrows(UnsupportedOperationException.class,
                () -> snapshot.parameters().remove("embed.token"));
    }

    /** A snapshot of a model with a different shape is rejected, and the model is unchanged. */
    @Test
    void snapshotOfDifferentModelIsRejected() {
        TransformerModel model = model(6);
        float[] before = scores(model);
        TransformerModel wider = new TransformerModel(
                BasicModelConfig.transformer(3, 4, 16, 1, 2, 16), TOKENIZER, 6);

        assertThrows(IllegalArgumentException.class,
                () -> model.restoreSnapshot(wider.saveSnapshot()));
        assertArrayEquals(before, scores(model), 0f);
    }

    /** Bigram models get snapshots too, through the same default methods. */
    @Test
    void worksForBigramModels() {
        BigramModel model = new BigramModel(BasicModelConfig.bigram(3, 4), TOKENIZER, 7);
        float[] before = model.nextTokenScores(0);
        ModelSnapshot snapshot = model.saveSnapshot();

        trainBriefly(model);
        model.restoreSnapshot(snapshot);

        assertArrayEquals(before, model.nextTokenScores(0), 0f);
    }
}
