package use_case.export_text;

/** Accepts a request to save the displayed continuation. */
public interface ExportTextInputBoundary {
    /**
     * Saves the snapshot on the calling thread and reports the outcome to the presenter.
     *
     * @param request the text and the user's selected destination
     */
    void execute(ExportTextInputData request);
}
