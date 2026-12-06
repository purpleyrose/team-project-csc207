package use_case.save_load_model;

/** Accepts a request to load a saved model. */
public interface LoadModelInputBoundary {
    /**
     * Loads the model on the calling thread, makes it the active model if loading
     * succeeds, and reports the outcome to the presenter.
     *
     * @param request the file to load
     */
    void execute(LoadModelInputData request);
}
