package use_case.save_load_model;

/**
 * The result of a successful save.
 *
 * @param fileName the name of the file written, without its directory
 */
public record SaveModelOutputData(String fileName) {
}
