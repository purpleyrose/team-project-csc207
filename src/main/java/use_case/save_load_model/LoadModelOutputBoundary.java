package use_case.save_load_model;

/** Reports the outcome of loading a model. */
public interface LoadModelOutputBoundary {
    /**
     * Reports that the model was loaded and is now the active model.
     *
     * @param outputData a summary of the loaded model
     */
    void prepareSuccessView(LoadModelOutputData outputData);

    /**
     * Reports that the model could not be loaded. The previous active model, if any,
     * is still active.
     *
     * @param message the reason, ready to show to the user
     */
    void prepareFailureView(String message);
}
