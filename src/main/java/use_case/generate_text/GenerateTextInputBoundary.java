package use_case.generate_text;

/**
 * Lets the controller request text generation from the active model.
 */
public interface GenerateTextInputBoundary {
    /**
     * Starts a generation request. Generated text, completion, and failures are
     * reported through {@link GenerateTextOutputBoundary}.
     * <p>
     * Each request ends with exactly one call to {@code prepareSuccessView()},
     * {@code prepareFailureView(message)}, or {@code prepareStoppedView()}.
     * <p>
     * If the model is missing or the settings are invalid, {@code prepareFailureView(message)}
     * will be the only callback.
     *
     * @param inputData the prompt, maximum number of new tokens, and temperature
     */
    void execute(GenerateTextInputData inputData);
}
