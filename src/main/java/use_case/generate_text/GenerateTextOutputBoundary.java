package use_case.generate_text;

/**
 * Receives decoded pieces in generation order, followed by one final callback
 * for success, failure or a stop.
 */
public interface GenerateTextOutputBoundary {

    /**
     * Delivers the text of one newly decoded token.
     *
     * @param text the piece to append, including its spaces and line breaks
     */
    void prepareProgressView(String text);

    /**
     * Signals that the generation request has finished successfully and all
     * generated text has been delivered.
     */
    void prepareSuccessView();

    /**
     * Signals that the generation request has failed.
     *
     * @param message an explanation the presenter can show to the user
     */
    void prepareFailureView(String message);

    /** Signals that the worker observed a stop request. Earlier progress callbacks remain valid. */
    void prepareStoppedView();
}
