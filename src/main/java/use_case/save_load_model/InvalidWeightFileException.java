package use_case.save_load_model;

/**
 * Thrown when a saved model file exists and can be read, but its contents are
 * not a valid model (for example, it is corrupted, truncated, or in an
 * unsupported format). Failures to read the file at all are reported as
 * {@link java.io.IOException} instead.
 */
public class InvalidWeightFileException extends Exception {

    /**
     * Creates an exception with a message describing what is wrong with the file.
     *
     * @param message the reason the file was rejected
     */
    public InvalidWeightFileException(String message) {
        super(message);
    }
}
