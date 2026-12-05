package data_access;

import model.TrainableModel;
import use_case.generate_text.GenerateTextDataAccessInterface;
import use_case.generate_text.ModelGeneration;

import java.util.Optional;

/**
 * Holds the model the app is currently using: the last one trained (or, later, loaded).
 * Train Model puts its model here when training ends, and Generate Text reads it.
 *
 * <p>Training runs on its own thread and generating on another, so the model is kept
 * in a {@code volatile} field: once it is set, every thread sees the new model.</p>
 */
public final class ActiveModelStore implements GenerateTextDataAccessInterface {

    /** The current model, or {@code null} before any model is trained or loaded. */
    private volatile TrainableModel model;

    /**
     * Makes a model the active one, replacing any previous model.
     *
     * @param model the model to use from now on
     * @throws IllegalArgumentException if {@code model} is null
     */
    public void setActiveModel(TrainableModel model) {
        if (model == null) {
            throw new IllegalArgumentException("The active model can't be null");
        }
        this.model = model;
    }

    /**
     * Returns the current model itself, for features such as saving it.
     *
     * @return the model, or an empty Optional before any model is trained or loaded
     */
    public Optional<TrainableModel> getModel() {
        return Optional.ofNullable(model);
    }

    @Override
    public Optional<ModelGeneration> getActiveModel() {
        TrainableModel current = model;
        return current == null ? Optional.empty() : Optional.of(new TrainedModelGeneration(current));
    }
}