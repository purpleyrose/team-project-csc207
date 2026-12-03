package use_case.generate_text;

/**
 * Holds the prompt, new-token limit and sampling temperature for one generation request.
 */
public class GenerateTextInputData {

    /** Prompt as entered, including spaces and line breaks. */
    private final String prompt;
    /** Maximum number of new tokens after the prompt. */
    private final int maxTokens;
    /** Temperature supplied for next-token sampling. */
    private final float temperature;

    /**
     * Captures the supplied values for validation by the use case.
     *
     * @param prompt the starting text, including any whitespace
     * @param maxTokens the maximum number of tokens to generate, excluding the prompt
     * @param temperature the value controlling randomness when sampling the next token
     */
    public GenerateTextInputData(String prompt, int maxTokens, float temperature) {
        this.prompt = prompt;
        this.maxTokens = maxTokens;
        this.temperature = temperature;
    }

    /**
     * Returns the text used to start generation.
     *
     * @return the prompt supplied by the user
     */
    public String getPrompt() {
        return prompt;
    }

    /**
     * Returns the maximum number of new tokens to generate.
     *
     * @return the token limit, excluding tokens in the prompt
     */
    public int getMaxTokens() {
        return maxTokens;
    }

    /**
     * Returns the temperature used to sample each new token.
     *
     * @return the temperature used to sample the next token
     */
    public float getTemperature() {
        return temperature;
    }

}
