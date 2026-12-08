package trainer;

import model.ModelSnapshot;
import model.TrainableModel;

/**
 * Keeps the best weights seen during a training run: the caretaker in the Memento pattern.
 *
 * <p>After every step the trainer calls {@link #record}. Whenever the smoothed loss reaches a
 * new low, the keeper asks the model for a {@link ModelSnapshot}. When training ends, the
 * trainer calls {@link #restoreBest}, which puts the best weights back if later steps made
 * the model worse. The keeper never looks inside a snapshot; it only holds it and hands it
 * back to the model.</p>
 *
 * <p>The comparison uses an exponential moving average of the step losses, not the raw
 * losses. Each step's loss comes from one small random batch, so it jumps around; the lowest
 * raw loss is usually a lucky batch, not the best weights. The average follows the real trend.
 * A loss that is NaN or infinite, for example after training diverges, is never a new low, and
 * it keeps the average NaN or infinite from then on, so the keeper still holds the weights from
 * before things went wrong.</p>
 */
final class BestModelKeeper {

    /** How much each new step's loss counts towards the smoothed loss. */
    static final float SMOOTHING = 0.1f;

    /** The snapshot with the lowest smoothed loss so far, or {@code null} before the first one. */
    private ModelSnapshot best;
    /** The smoothed loss when {@link #best} was taken. */
    private float bestSmoothedLoss = Float.POSITIVE_INFINITY;
    /** The raw loss of the step when {@link #best} was taken. */
    private float bestStepLoss = Float.NaN;
    /** The step when {@link #best} was taken, or 0 before the first one. */
    private int bestStep;
    /** The smoothed loss after the latest step, or NaN before the first step. */
    private float smoothedLoss = Float.NaN;
    /** The latest step recorded, or 0 before the first one. */
    private int lastStep;
    /** The raw loss of the latest step. */
    private float lastStepLoss = Float.NaN;

    /**
     * Records one finished training step, and saves the model's weights if the smoothed loss
     * is the lowest so far.
     *
     * @param model the model being trained, with the weights it has after this step
     * @param step  the step number, starting at 1
     * @param loss  the loss this step reported
     * @return {@code true} if this step's weights were saved as the new best
     */
    boolean record(TrainableModel model, int step, float loss) {
        // Start the average at the first loss. After that, a NaN or infinite loss stays in the
        // average for good: once the loss is NaN the weights are too, so no later step can be
        // trusted as a new best.
        smoothedLoss = lastStep == 0
                ? loss
                : (1 - SMOOTHING) * smoothedLoss + SMOOTHING * loss;
        lastStep = step;
        lastStepLoss = loss;
        if (!(smoothedLoss < bestSmoothedLoss)) {
            // Also false for NaN, so a diverged run never replaces the best weights.
            return false;
        }
        best = model.saveSnapshot();
        bestSmoothedLoss = smoothedLoss;
        bestStepLoss = loss;
        bestStep = step;
        return true;
    }

    /**
     * Puts the best weights back into the model, unless the latest step already has them.
     *
     * @param model the model being trained
     * @return {@code true} if earlier weights were restored
     */
    boolean restoreBest(TrainableModel model) {
        if (best == null || bestStep == lastStep) {
            return false;
        }
        model.restoreSnapshot(best);
        return true;
    }

    /**
     * Returns the raw loss of the step whose weights the model ends up with after
     * {@link #restoreBest}: the best step if there is one, otherwise the latest step.
     *
     * @return that step's loss, or NaN if nothing was recorded
     */
    float keptStepLoss() {
        return best == null ? lastStepLoss : bestStepLoss;
    }

    /**
     * Returns the step whose weights are the best so far.
     *
     * @return that step, or 0 if no step has had a finite loss
     */
    int bestStep() {
        return bestStep;
    }
}
