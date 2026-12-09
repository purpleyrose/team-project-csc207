package use_case.save_load_model;

import entities.Model;
import java.io.IOException;
import java.util.Optional;

/** Writes the active model to the chosen file and reports the outcome to the presenter. */
public final class SaveModelInteractor implements SaveModelInputBoundary {

    /** Message shown when there is nothing to save. */
    static final String NO_MODEL_MESSAGE = "Train or load a model before saving.";

    /** Supplies the model to save. */
    private final ActiveModelAccess activeModel;
    /** Writes the model file. */
    private final ModelWeightsDataAccessInterface weights;
    /** Receives one result for each request. */
    private final SaveModelOutputBoundary presenter;

    /**
     * Creates the Save Model use case.
     *
     * @param activeModel the source of the model to save
     * @param weights     the gateway that writes model files
     * @param presenter   the recipient of the result
     */
    public SaveModelInteractor(ActiveModelAccess activeModel,
                               ModelWeightsDataAccessInterface weights,
                               SaveModelOutputBoundary presenter) {
        this.activeModel = activeModel;
        this.weights = weights;
        this.presenter = presenter;
    }

    @Override
    public void execute(SaveModelInputData request) {
        Optional<Model> model = activeModel.currentModel();
        if (model.isEmpty()) {
            presenter.prepareFailureView(NO_MODEL_MESSAGE);
            return;
        }
        String fileName = FileNames.of(request.path());
        try {
            weights.save(request.path().toString(), model.get());
        } catch (IOException | RuntimeException error) {
            presenter.prepareFailureView(
                    FileNames.withDetail("Could not save " + fileName + ".", error));
            return;
        }
        presenter.prepareSuccessView(new SaveModelOutputData(fileName));
    }
}
