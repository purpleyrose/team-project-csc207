package trainer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.CharTokenizer;
import model.BasicModelConfig;
import model.TransformerModel;
import org.junit.jupiter.api.Test;

/** Tests for {@link BestModelKeeper}. */
class BestModelKeeperTest {

    /** The tokens every test runs the model on. */
    private static final int[] TOKENS = {0, 1, 2, 1};

    /**
     * Creates a small transformer over a, b and c. Different seeds stand for the weights
     * at different training steps.
     *
     * @param seed seed for the weights
     * @return the model
     */
    private static TransformerModel weights(long seed) {
        return new TransformerModel(BasicModelConfig.transformer(3, 4, 8, 1, 2, 16),
                CharTokenizer.fromText("abc"), seed);
    }

    /**
     * Returns the model's scores for {@link #TOKENS}.
     *
     * @param model the model
     * @return the scores, row by row
     */
    private static float[] scores(TransformerModel model) {
        return model.forward(TOKENS).data().toArray();
    }

    /**
     * Gives the model the weights of the model built with this seed, as if a training step
     * had produced them.
     *
     * @param model the model being "trained"
     * @param seed  which weights to give it
     */
    private static void becomes(TransformerModel model, long seed) {
        model.loadParameters(weights(seed).parameters());
    }

    /** The first step is always the best so far. */
    @Test
    void theFirstStepIsSaved() {
        BestModelKeeper keeper = new BestModelKeeper();

        assertTrue(keeper.record(weights(1), 1, 2.0f));
        assertEquals(1, keeper.bestStep());
    }

    /** A falling loss saves each step as the new best. */
    @Test
    void fallingLossSavesEachStep() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);

        keeper.record(model, 1, 2.0f);
        becomes(model, 2);
        assertTrue(keeper.record(model, 2, 1.0f));
        assertEquals(2, keeper.bestStep());
    }

    /** When the loss gets worse, the model gets the best step's weights back. */
    @Test
    void restoresTheBestWeightsWhenLaterStepsAreWorse() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);
        final float[] best = scores(model);

        keeper.record(model, 1, 1.0f);
        becomes(model, 2);
        assertFalse(keeper.record(model, 2, 5.0f), "a worse step isn't saved");

        assertTrue(keeper.restoreBest(model));
        assertArrayEquals(best, scores(model), 0f);
        assertEquals(1.0f, keeper.keptStepLoss());
    }

    /** When the latest step is the best one, nothing is restored. */
    @Test
    void keepsTheLatestWeightsWhenTheyAreTheBest() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);
        keeper.record(model, 1, 2.0f);
        becomes(model, 2);
        keeper.record(model, 2, 1.0f);
        float[] latest = scores(model);

        assertFalse(keeper.restoreBest(model));
        assertArrayEquals(latest, scores(model), 0f);
        assertEquals(1.0f, keeper.keptStepLoss());
    }

    /**
     * One lucky batch early on doesn't become the best: the smoothed loss keeps falling with
     * the real trend, so the latest weights are kept.
     */
    @Test
    void luckyBatchEarlyOnIsNotTheBest() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);
        float[] losses = {3.0f, 0.5f, 2.5f, 2.4f, 2.3f, 2.2f, 2.1f, 2.0f, 1.9f, 1.8f};

        for (int step = 1; step <= losses.length; step++) {
            becomes(model, step);
            keeper.record(model, step, losses[step - 1]);
        }

        assertEquals(losses.length, keeper.bestStep());
        assertFalse(keeper.restoreBest(model));
    }

    /** A step whose loss is NaN never replaces the best weights, so a diverged run is undone. */
    @Test
    void nanLossIsNeverTheBest() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);
        final float[] best = scores(model);
        keeper.record(model, 1, 1.0f);

        becomes(model, 2);
        assertFalse(keeper.record(model, 2, Float.NaN));
        becomes(model, 3);
        assertFalse(keeper.record(model, 3, 0.1f), "once the average is NaN, nothing is a new low");

        assertTrue(keeper.restoreBest(model));
        assertArrayEquals(best, scores(model), 0f);
    }

    /** An infinite loss isn't the best either. */
    @Test
    void anInfiniteLossIsNeverTheBest() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);
        keeper.record(model, 1, 1.0f);
        becomes(model, 2);

        assertFalse(keeper.record(model, 2, Float.POSITIVE_INFINITY));
        assertTrue(keeper.restoreBest(model));
    }

    /** With no steps recorded, there is nothing to restore and no loss to report. */
    @Test
    void nothingRecordedMeansNothingToRestore() {
        BestModelKeeper keeper = new BestModelKeeper();

        assertFalse(keeper.restoreBest(weights(1)));
        assertTrue(Float.isNaN(keeper.keptStepLoss()));
        assertEquals(0, keeper.bestStep());
    }

    /** If every loss is NaN, the model is left as it is and the last loss is reported. */
    @Test
    void allNanLossesLeaveTheModelAlone() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);
        keeper.record(model, 1, Float.NaN);
        becomes(model, 2);
        keeper.record(model, 2, Float.NaN);
        float[] latest = scores(model);

        assertFalse(keeper.restoreBest(model));
        assertArrayEquals(latest, scores(model), 0f);
        assertTrue(Float.isNaN(keeper.keptStepLoss()));
    }

    /** The smoothed loss gives each new step a weight of {@link BestModelKeeper#SMOOTHING}. */
    @Test
    void smoothingFollowsTheMovingAverage() {
        BestModelKeeper keeper = new BestModelKeeper();
        TransformerModel model = weights(1);
        keeper.record(model, 1, 1.0f);

        // The average becomes 0.9 * 1.0 + 0.1 * 1.5 = 1.05, which is worse than 1.0.
        assertFalse(keeper.record(model, 2, 1.5f));
        // Then 0.9 * 1.05 + 0.1 * 0.4 = 0.985, a new low.
        assertTrue(keeper.record(model, 3, 0.4f));
        assertEquals(3, keeper.bestStep());
    }
}
