package use_case.gutenberg_search;

/** A failed search at the external catalogue (HTTP, network, or invalid data). */
public class SearchDataAccessException extends RuntimeException {
    /**
     * Creates an exception with a message.
     *
     * @param message the failure description
     */
    public SearchDataAccessException(String message) {
        super(message);
    }

    /**
     * Creates an exception with a message and underlying cause.
     *
     * @param message the failure description
     * @param cause the underlying cause
     */
    public SearchDataAccessException(String message, Throwable cause) {
        super(message, cause);
    }
}
