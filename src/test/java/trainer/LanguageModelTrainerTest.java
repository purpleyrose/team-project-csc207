package trainer;

import entities.CharTokenizer;
import entities.Corpus;
import entities.Model;
import model.BasicModelConfig;
import model.BigramModel;
import model.DefaultModelFactory;
import model.TransformerModel;
import org.junit.jupiter.api.Test;
import torch.autograd.Variable;
import use_case.train_model.TrainModelInputData;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests for {@link LanguageModelTrainer}. */
class LanguageModelTrainerTest {

    /** A corpus whose text is fixed. */
    private static Corpus corpus(String text) {
        return new Corpus(Collections.emptyList()) {
            @Override
            public String getFullText() {
                return text;
            }
        };
    }

    private static TrainModelInputData input(int context, int steps, float lr) {
        return new TrainModelInputData(1, 1, 8, context, 8, steps, 7, lr);
    }

    @Test
    void learnsAPerfectlyPredictableText() {
        // After "a" always comes "b", after "b" always "c", after "c" always "a".
        List<Float> losses = new ArrayList<>();
        Model[] trained = new Model[1];
        float last = new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.BIGRAM,
                m -> trained[0] = m)
                .train(corpus("abc".repeat(50)), input(16, 200, 0.1f), (s, t, l) -> losses.add(l));

        assertEquals(200, losses.size());
        assertTrue(losses.get(0) > 1.0f, "starts near ln 3");
        assertTrue(last < 0.05f, "ends near zero, got " + last);
        BigramModel model = (BigramModel) trained[0];
        float[] afterA = model.nextTokenScores(0);
        assertTrue(afterA[1] > afterA[0] && afterA[1] > afterA[2], "'b' is the best guess after 'a'");
    }

    @Test
    void reportsEveryStepInOrder() {
        List<Integer> steps = new ArrayList<>();
        new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.BIGRAM)
                .train(corpus("hello world"), input(4, 5, 0.01f), (s, t, l) -> {
                    steps.add(s);
                    assertEquals(5, t);
                });
        assertEquals(List.of(1, 2, 3, 4, 5), steps);
    }

    @Test
    void contextLongerThanTheTextIsShortened() {
        float loss = new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.BIGRAM)
                .train(corpus("tiny"), input(256, 3, 0.01f), (s, t, l) -> { });
        assertTrue(Float.isFinite(loss));
    }

    @Test
    void stopsEarlyWhenInterruptedAndKeepsTheFlag() {
        List<Integer> steps = new ArrayList<>();
        Model[] trained = new Model[1];
        try {
            new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.BIGRAM,
                    m -> trained[0] = m)
                    .train(corpus("abcabcabc"), input(4, 100, 0.01f), (s, t, l) -> {
                        steps.add(s);
                        if (s == 3) {
                            Thread.currentThread().interrupt();
                        }
                    });
            assertEquals(List.of(1, 2, 3), steps);
            assertTrue(Thread.currentThread().isInterrupted(), "the interactor needs the flag");
            assertNotNull(trained[0], "a stopped run still hands over its model");
        } finally {
            Thread.interrupted();
        }
    }

    /**
     * Settings for a small, fast transformer.
     *
     * @param context tokens per window
     * @param steps   training steps
     * @return the settings
     */
    private static TrainModelInputData smallTransformer(int context, int steps) {
        // 1 layer, 2 heads, embedding 16, batch 4, seed 7, learning rate 0.01.
        return new TrainModelInputData(1, 2, 16, context, 4, steps, 7, 1e-2f);
    }

    /**
     * In "abcb" repeated, what follows "b" depends on the token before it, so a bigram's
     * loss can't go below about 0.35. The trained transformer gets well under that.
     */
    @Test
    void transformerLearnsWhatABigramCannot() {
        Model[] trained = new Model[1];
        float last = new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.TRANSFORMER,
                m -> trained[0] = m)
                .train(corpus("abcb".repeat(100)), smallTransformer(8, 300), (s, t, l) -> { });

        assertInstanceOf(TransformerModel.class, trained[0]);
        assertTrue(last < 0.2f, "should beat the bigram floor of about 0.35, got " + last);
    }

    /** The transformer uses the form's layers, heads and embedding size, with a 4x feed-forward layer. */
    @Test
    void transformerUsesTheFormSettings() {
        Model[] trained = new Model[1];
        new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.TRANSFORMER, m -> trained[0] = m)
                .train(corpus("hello world"), new TrainModelInputData(2, 4, 8, 4, 2, 1, 7, 1e-3f),
                        (s, t, l) -> { });

        assertEquals("transformer", trained[0].config().getArchitecture());
        assertEquals(2, trained[0].config().getNLayers());
        assertEquals(4, trained[0].config().getNHeads());
        assertEquals(8, trained[0].config().getDModel());
        assertEquals(32, trained[0].config().getDFf());
        assertEquals(4, trained[0].config().getContextLength());
    }

    /** A context longer than the text is shortened for the transformer too. */
    @Test
    void transformerContextLongerThanTheTextIsShortened() {
        float loss = new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.TRANSFORMER)
                .train(corpus("tiny"), smallTransformer(256, 2), (s, t, l) -> { });

        assertTrue(Float.isFinite(loss));
    }

    /**
     * The batch loss is the average of each window's own loss, so windows are run separately
     * and never see each other's tokens.
     */
    @Test
    void batchLossIsTheAverageOfSeparateWindows() {
        TransformerModel model = new TransformerModel(BasicModelConfig.transformer(3, 4, 8, 1, 2, 16),
                CharTokenizer.fromText("abc"), 3);
        Batch batch = new Batch(new int[]{0, 1, 2, 1, 2, 2, 0, 1}, new int[]{1, 2, 1, 0, 2, 0, 1, 1});

        float together = LanguageModelTrainer.batchLoss(model, batch, 4).item();
        float first = Variable.crossEntropy(model.forward(new int[]{0, 1, 2, 1}), new int[]{1, 2, 1, 0}).item();
        float second = Variable.crossEntropy(model.forward(new int[]{2, 2, 0, 1}), new int[]{2, 0, 1, 1}).item();

        assertEquals((first + second) / 2, together, 1e-5f);
    }

    /** An architecture the trainer can't build is rejected straight away. */
    @Test
    void rejectsUnknownArchitectures() {
        assertThrows(IllegalArgumentException.class,
                () -> new LanguageModelTrainer(new DefaultModelFactory(), "lstm"));
    }
}