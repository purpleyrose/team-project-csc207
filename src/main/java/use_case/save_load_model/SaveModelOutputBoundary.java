package use_case.save_load_model;

/** Reports the outcome of saving a model. */
public interface SaveModelOutputBoundary {
    /**
     * Reports that the model was written.
     *
     * @param outputData the file that was written
     */
    void prepareSuccessView(SaveModelOutputData outputData);

    /**
     * Reports that the model could not be saved.
     *
     * @param message the reason, ready to show to the user
     */
    void prepareFailureView(String message);
}
