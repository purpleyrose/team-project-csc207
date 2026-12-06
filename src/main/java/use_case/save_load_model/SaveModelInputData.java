package use_case.save_load_model;

import java.nio.file.Path;

/**
 * The file the user chose to save the active model to.
 *
 * @param path the destination file; an existing file at this path is replaced
 */
public record SaveModelInputData(Path path) {
}
