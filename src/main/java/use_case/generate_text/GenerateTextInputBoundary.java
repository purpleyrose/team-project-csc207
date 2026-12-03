package use_case.generate_text;

/**
 * Lets the controller request text generation from the active model.
 */
public interface GenerateTextInputBoundary {
    /**
     * Runs one request on the calling thread and reports each decoded piece
     * through {@link GenerateTextOutputBoundary#prepareProgressView(String)}.
     *
     * <p>The final callback reports success, failure or a stop. Invalid settings
     * or a missing model produce a failure before the first progress update.
     * An interrupt observed when the final outcome is chosen takes precedence
     * and produces {@link GenerateTextOutputBoundary#prepareStoppedView()}.</p>
     *
     * @param inputData the prompt, maximum number of new tokens, and temperature
     */
    void execute(GenerateTextInputData inputData);
}
