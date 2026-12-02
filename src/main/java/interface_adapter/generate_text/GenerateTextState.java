package interface_adapter.generate_text;

/**
 * Holds the generated text, status, and error message shown on the Generate screen.
 * A new instance starts idle with empty output.
 */
public class GenerateTextState {
    private final StringBuilder generatedText = new StringBuilder();
    private GenerateTextStatus status = GenerateTextStatus.IDLE;
    private String errorMessage = "";

    /**
     * Returns the decoded pieces joined in the order they arrived.
     *
     * @return the generated text, including spaces and line breaks
     */
    public String getGeneratedText() {
        return generatedText.toString();
    }

    /**
     * Returns the current phase of generation.
     *
     * @return the current {@link GenerateTextStatus}
     */
    public GenerateTextStatus getStatus() {
        return status;
    }

    /**
     * Returns the message the view can display when generation fails.
     *
     * @return the failure message, or an empty string if there is no error
     */
    public String getErrorMessage() {
        return errorMessage;
    }

    /** Starts a new request and clears the previous output and error. */
    public void startGeneration() {
        generatedText.setLength(0);
        errorMessage = "";
        status = GenerateTextStatus.RUNNING;
    }

    /**
     * Appends one decoded piece exactly as received.
     *
     * @param text the next piece of generated text
     */
    public void appendText(String text) {
        generatedText.append(text);
    }

    /** Marks the request as complete and keeps the generated output available. */
    public void finishGeneration() {
        status = GenerateTextStatus.DONE;
    }


    /**
     * Records a failure and preserves any text generated before it.
     *
     * @param message the explanation to display to the user
     */
    public void failGeneration(String message) {
        errorMessage = message;
        status = GenerateTextStatus.FAILED;
    }

    /** Marks the request as stopped and preserves the generated text. */
    public void stopGeneration() {
        status = GenerateTextStatus.STOPPED;
    }
}
