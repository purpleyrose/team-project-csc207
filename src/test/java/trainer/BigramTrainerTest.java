package trainer;

import entities.Corpus;
import entities.Model;
import model.BigramModel;
import model.DefaultModelFactory;
import org.junit.jupiter.api.Test;
import use_case.train_model.TrainModelInputData;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** Tests for {@link BigramTrainer}. */
class BigramTrainerTest {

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
        float last = new BigramTrainer(new DefaultModelFactory(), m -> trained[0] = m)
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
        new BigramTrainer(new DefaultModelFactory())
                .train(corpus("hello world"), input(4, 5, 0.01f), (s, t, l) -> {
                    steps.add(s);
                    assertEquals(5, t);
                });
        assertEquals(List.of(1, 2, 3, 4, 5), steps);
    }

    @Test
    void contextLongerThanTheTextIsShortened() {
        float loss = new BigramTrainer(new DefaultModelFactory())
                .train(corpus("tiny"), input(256, 3, 0.01f), (s, t, l) -> { });
        assertTrue(Float.isFinite(loss));
    }

    @Test
    void stopsEarlyWhenInterruptedAndKeepsTheFlag() {
        List<Integer> steps = new ArrayList<>();
        Model[] trained = new Model[1];
        try {
            new BigramTrainer(new DefaultModelFactory(), m -> trained[0] = m)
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
}
