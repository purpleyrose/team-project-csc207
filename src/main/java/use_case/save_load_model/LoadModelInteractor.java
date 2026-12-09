package use_case.save_load_model;

import entities.Model;
import entities.ModelConfig;
import java.io.IOException;

/**
 * Reads a saved model, makes it the active model, and reports the outcome to the presenter.
 * If loading fails, the active model is left unchanged.
 */
public final class LoadModelInteractor implements LoadModelInputBoundary {

    /** Reads model files. */
    private final ModelWeightsDataAccessInterface weights;
    /** Receives the loaded model. */
    private final ActiveModelAccess activeModel;
    /** Receives one result for each request. */
    private final LoadModelOutputBoundary presenter;

    /**
     * Creates the Load Model use case.
     *
     * @param weights     the gateway that reads model files
     * @param activeModel where the loaded model is made active
     * @param presenter   the recipient of the result
     */
    public LoadModelInteractor(ModelWeightsDataAccessInterface weights,
                               ActiveModelAccess activeModel,
                               LoadModelOutputBoundary presenter) {
        this.weights = weights;
        this.activeModel = activeModel;
        this.presenter = presenter;
    }

    @Override
    public void execute(LoadModelInputData request) {
        String fileName = FileNames.of(request.path());
        Model model;
        try {
            model = weights.load(request.path().toString());
        } catch (InvalidWeightFileException error) {
            presenter.prepareFailureView(
                    FileNames.withDetail(fileName + " is not a valid model file.", error));
            return;
        } catch (IOException | RuntimeException error) {
            presenter.prepareFailureView(
                    FileNames.withDetail("Could not open " + fileName + ".", error));
            return;
        }
        activeModel.setCurrentModel(model);
        ModelConfig config = model.config();
        presenter.prepareSuccessView(new LoadModelOutputData(
                fileName, config.getArchitecture(), config.getVocabSize(),
                config.getContextLength()));
    }
}
