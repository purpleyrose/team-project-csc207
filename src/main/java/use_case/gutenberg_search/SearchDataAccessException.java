package use_case.gutenberg_search;

/** A failed search at the external catalogue (HTTP, network, or invalid data). */
public class SearchDataAccessException extends RuntimeException {
    public SearchDataAccessException(String message) {
        super(message);
    }

    public SearchDataAccessException(String message, Throwable cause) {
        super(message, cause);
    }
}
