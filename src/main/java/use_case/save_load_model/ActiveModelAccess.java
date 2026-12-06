package use_case.save_load_model;

import java.util.Optional;

import entities.Model;

/**
 * Reads and replaces the model the rest of the app is using.
 *
 * <p>Save Model reads the active model from here, and Load Model puts the loaded
 * model here, so Generate Text uses it next. The method names differ from
 * {@code GenerateTextDataAccessInterface#getActiveModel()} so one store can
 * implement both interfaces.</p>
 */
public interface ActiveModelAccess {

    /**
     * Returns the active model.
     *
     * @return the active model, or an empty {@link Optional} if none has been trained or loaded
     */
    Optional<Model> currentModel();

    /**
     * Makes the given model the active model, replacing any previous one.
     *
     * @param model the model to use; never {@code null}
     */
    void setCurrentModel(Model model);
}
