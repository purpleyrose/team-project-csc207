package use_case.save_load_model;

import java.nio.file.Path;

/**
 * The model file the user chose to load.
 *
 * @param path the {@code .tgsw} file to read
 */
public record LoadModelInputData(Path path) {
}
