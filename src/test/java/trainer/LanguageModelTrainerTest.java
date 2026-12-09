package trainer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.CharTokenizer;
import entities.Corpus;
import entities.Model;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import model.BasicModelConfig;
import model.BigramModel;
import model.DefaultModelFactory;
import model.TransformerModel;
import org.junit.jupiter.api.Test;
import torch.autograd.Parameter;
import torch.autograd.Variable;
import torch.optim.AdamW;
import use_case.train_model.TrainModelInputData;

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
    void learnsPerfectlyPredictableText() {
        // After "a" always comes "b", after "b" always "c", after "c" always "a".
        List<Float> losses = new ArrayList<>();
        Model[] trained = new Model[1];
        float last = new LanguageModelTrainer(new DefaultModelFactory(),
                LanguageModelTrainer.BIGRAM, m -> trained[0] = m)
                .train(corpus("abc".repeat(50)), input(16, 200, 0.1f), (s, t, l) -> losses.add(l));

        assertEquals(200, losses.size());
        assertTrue(losses.get(0) > 1.0f, "starts near ln 3");
        assertTrue(last < 0.05f, "ends near zero, got " + last);
        BigramModel model = (BigramModel) trained[0];
        float[] afterA = model.nextTokenScores(0);
        assertTrue(afterA[1] > afterA[0] && afterA[1] > afterA[2],
                "'b' is the best guess after 'a'");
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
        float loss = new LanguageModelTrainer(new DefaultModelFactory(),
                LanguageModelTrainer.BIGRAM)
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
    void transformerLearnsWhatBigramCannot() {
        Model[] trained = new Model[1];
        float last = new LanguageModelTrainer(new DefaultModelFactory(),
                LanguageModelTrainer.TRANSFORMER, m -> trained[0] = m)
                .train(corpus("abcb".repeat(100)), smallTransformer(8, 300), (s, t, l) -> { });

        assertInstanceOf(TransformerModel.class, trained[0]);
        assertTrue(last < 0.2f, "should beat the bigram floor of about 0.35, got " + last);
    }

    /**
     * The transformer uses the form's layers, heads and embedding size, with a 4x feed-forward
     * layer.
     */
    @Test
    void transformerUsesTheFormSettings() {
        Model[] trained = new Model[1];
        new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.TRANSFORMER,
                m -> trained[0] = m)
                .train(corpus("hello world"), new TrainModelInputData(2, 4, 8, 4, 2, 1, 7, 1e-3f),
                        (s, t, l) -> { });

        assertEquals("transformer", trained[0].config().getArchitecture());
        assertEquals(2, trained[0].config().getNumLayers());
        assertEquals(4, trained[0].config().getNumHeads());
        assertEquals(8, trained[0].config().getModelDim());
        assertEquals(32, trained[0].config().getFeedForwardDim());
        assertEquals(4, trained[0].config().getContextLength());
    }

    /** A context longer than the text is shortened for the transformer too. */
    @Test
    void transformerContextLongerThanTheTextIsShortened() {
        float loss = new LanguageModelTrainer(new DefaultModelFactory(),
                LanguageModelTrainer.TRANSFORMER)
                .train(corpus("tiny"), smallTransformer(256, 2), (s, t, l) -> { });

        assertTrue(Float.isFinite(loss));
    }

    /**
     * Creates the small transformer used by the step tests.
     *
     * @return the model
     */
    private static TransformerModel stepModel() {
        return new TransformerModel(BasicModelConfig.transformer(3, 4, 8, 1, 2, 16),
                CharTokenizer.fromText("abc"), 3);
    }

    /** Two windows of four tokens over a, b and c. */
    private static final Batch TWO_WINDOWS =
            new Batch(new int[] {0, 1, 2, 1, 2, 2, 0, 1}, new int[] {1, 2, 1, 0, 2, 0, 1, 1});

    /**
     * A step's loss is the average of each window's own loss, so windows are run separately
     * and never see each other's tokens.
     */
    @Test
    void stepLossIsTheAverageOfSeparateWindows() throws InterruptedException {
        TransformerModel model = stepModel();
        float first = Variable.crossEntropy(model.forward(new int[] {0, 1, 2, 1}),
                new int[] {1, 2, 1, 0}).item();
        float second = Variable.crossEntropy(model.forward(new int[] {2, 2, 0, 1}),
                new int[] {2, 0, 1, 1}).item();
        List<Parameter> parameters = model.trainableParameters();

        float loss = LanguageModelTrainer.trainingStep(model, parameters, TWO_WINDOWS, 4,
                new AdamW(parameters, 1e-2f, 0f), null);

        assertEquals((first + second) / 2, loss, 1e-5f);
    }

    /**
     * A step on worker threads gives exactly the same loss and weights as the same step run
     * on one thread, because the windows' gradients are added in window order either way.
     */
    @Test
    void parallelStepMatchesSequentialStepExactly() throws InterruptedException {
        TransformerModel sequential = stepModel();
        TransformerModel parallel = stepModel();
        List<Parameter> sequentialParameters = sequential.trainableParameters();
        List<Parameter> parallelParameters = parallel.trainableParameters();
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            float sequentialLoss = LanguageModelTrainer.trainingStep(sequential,
                    sequentialParameters,
                    TWO_WINDOWS, 4, new AdamW(sequentialParameters, 1e-2f, 0f), null);
            float parallelLoss = LanguageModelTrainer.trainingStep(parallel, parallelParameters,
                    TWO_WINDOWS, 4, new AdamW(parallelParameters, 1e-2f, 0f), pool);

            assertEquals(sequentialLoss, parallelLoss, 0f);
            for (int i = 0; i < sequentialParameters.size(); i++) {
                assertArrayEquals(sequentialParameters.get(i).value().toArray(),
                        parallelParameters.get(i).value().toArray(), 0f);
            }
        } finally {
            pool.shutdownNow();
        }
    }

    /** After a step, no private worker leaf is left bound: the model reads the updated weights. */
    @Test
    void stepLeavesNoWorkerLeavesBound() throws InterruptedException {
        TransformerModel model = stepModel();
        List<Parameter> parameters = model.trainableParameters();

        LanguageModelTrainer.trainingStep(model, parameters, TWO_WINDOWS, 4,
                new AdamW(parameters, 1e-2f, 0f), null);

        for (Parameter parameter : parameters) {
            assertSame(parameter.value(), parameter.get().data(),
                    "the shared leaf is in use again");
        }
    }

    /**
     * The trainer keeps the weights from the step with the lowest smoothed loss, and returns
     * the loss that step reported. A high learning rate makes the loss jump around, so the
     * best step is usually not the last one.
     */
    @Test
    void returnsTheLossOfTheStepWhoseWeightsItKeeps() {
        List<Float> losses = new ArrayList<>();
        float kept = new LanguageModelTrainer(new DefaultModelFactory(),
                LanguageModelTrainer.BIGRAM)
                .train(corpus("abcab cbaacb ".repeat(20)), input(8, 60, 3f),
                        (s, t, l) -> losses.add(l));

        // The same moving average BestModelKeeper uses.
        float smoothed = Float.NaN;
        float lowest = Float.POSITIVE_INFINITY;
        int bestIndex = -1;
        for (int i = 0; i < losses.size(); i++) {
            float loss = losses.get(i);
            smoothed = Float.isNaN(smoothed)
                    ? loss
                    : (1 - BestModelKeeper.SMOOTHING) * smoothed + BestModelKeeper.SMOOTHING * loss;
            if (smoothed < lowest) {
                lowest = smoothed;
                bestIndex = i;
            }
        }
        assertEquals(losses.get(bestIndex), kept, 0f);
    }

    /** A stopped run also gets its best weights back before the model is handed over. */
    @Test
    void stoppedRunStillReturnsItsBestStep() {
        List<Float> losses = new ArrayList<>();
        try {
            float kept = new LanguageModelTrainer(new DefaultModelFactory(),
                    LanguageModelTrainer.BIGRAM)
                    .train(corpus("abcabcabc"), input(4, 100, 0.01f), (s, t, l) -> {
                        losses.add(l);
                        if (s == 5) {
                            Thread.currentThread().interrupt();
                        }
                    });
            assertEquals(5, losses.size());
            assertTrue(losses.contains(kept), "the returned loss is one of the steps' losses");
        } finally {
            Thread.interrupted();
        }
    }

    /** A whole training run gives the same final loss with 1 worker thread and with 4. */
    @Test
    void wholeRunIsTheSameWithAnyNumberOfThreads() {
        Corpus text = corpus("abcb".repeat(50));
        float oneThread = new LanguageModelTrainer(new DefaultModelFactory(),
                LanguageModelTrainer.TRANSFORMER, m -> { }, 1)
                .train(text, smallTransformer(8, 20), (s, t, l) -> { });
        float fourThreads = new LanguageModelTrainer(new DefaultModelFactory(),
                LanguageModelTrainer.TRANSFORMER, m -> { }, 4)
                .train(text, smallTransformer(8, 20), (s, t, l) -> { });

        assertEquals(oneThread, fourThreads, 0f);
    }

    /** A thread count of zero is rejected. */
    @Test
    void rejectsZeroThreads() {
        assertThrows(IllegalArgumentException.class,
                () -> new LanguageModelTrainer(new DefaultModelFactory(),
                        LanguageModelTrainer.TRANSFORMER, m -> { }, 0));
    }

    /** An architecture the trainer can't build is rejected straight away. */
    @Test
    void rejectsUnknownArchitectures() {
        assertThrows(IllegalArgumentException.class,
                () -> new LanguageModelTrainer(new DefaultModelFactory(), "lstm"));
    }
}