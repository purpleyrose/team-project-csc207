package use_case.save_load_model;

/** Accepts a request to save the active model. */
public interface SaveModelInputBoundary {
    /**
     * Saves the active model on the calling thread and reports the outcome to the presenter.
     *
     * @param request the destination file
     */
    void execute(SaveModelInputData request);
}
