package data_access;

import entities.Model;
import java.util.Optional;
import model.TrainableModel;
import use_case.generate_text.GenerateTextDataAccessInterface;
import use_case.generate_text.ModelGeneration;
import use_case.save_load_model.ActiveModelAccess;

/**
 * Holds the model the app is currently using: the last one trained or loaded.
 * Train Model and Load Model put their model here, Generate Text reads it, and Save Model
 * writes it to a file.
 *
 * <p>Training runs on its own thread and generating on another, so the model is kept
 * in a {@code volatile} field: once it is set, every thread sees the new model.</p>
 */
public final class ActiveModelStore implements GenerateTextDataAccessInterface, ActiveModelAccess {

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
        return current == null
                ? Optional.empty()
                : Optional.of(new TrainedModelGeneration(current));
    }

    @Override
    public Optional<Model> currentModel() {
        return Optional.ofNullable(model);
    }

    /**
     * Makes a loaded model the active one. Generation needs a {@link TrainableModel}; every
     * model {@code DefaultModelFactory} builds is one, so this only fails for a new
     * architecture that is not.
     *
     * @param model the model to use from now on
     * @throws IllegalArgumentException if {@code model} is null or not a {@link TrainableModel}
     */
    @Override
    public void setCurrentModel(Model model) {
        if (!(model instanceof TrainableModel trainable)) {
            throw new IllegalArgumentException(model == null
                    ? "The active model can't be null"
                    : "Can't generate with a " + model.config().getArchitecture() + " model");
        }
        setActiveModel(trainable);
    }
}
