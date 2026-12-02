package interface_adapter.generate_text;

import use_case.generate_text.GenerateTextInputBoundary;
import use_case.generate_text.GenerateTextInputData;

/**
 * Converts Generate screen inputs into a request for the Generate Text use case.
 */
public class GenerateTextController {
    private final GenerateTextInputBoundary interactor;

    /**
     * Creates a controller that forwards generation requests to the input boundary.
     *
     * @param interactor the use case that handles generation requests
     */
    public GenerateTextController(GenerateTextInputBoundary interactor) {
        this.interactor = interactor;
    }

    /**
     * Runs generation on the calling thread. The Swing view should call this
     * method from its background worker.
     *
     * @param prompt the prompt as entered, including spaces and line breaks
     * @param maxTokens the maximum number of new tokens to generate
     * @param temperature the sampling temperature
     */
    public void execute(String prompt, int maxTokens, float temperature) {
        GenerateTextInputData request = new GenerateTextInputData(prompt, maxTokens, temperature);
        interactor.execute(request);
    }
}
