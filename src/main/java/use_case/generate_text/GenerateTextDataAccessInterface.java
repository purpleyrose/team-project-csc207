package use_case.generate_text;

import java.util.Optional;

/**
 * Provides access to the active model for text generation.
 */
@FunctionalInterface
public interface GenerateTextDataAccessInterface {

    /**
     * Looks up the active model and its matching tokenizer for this request.
     *
     * @return the generation adapter, or an empty {@link Optional} if no model is available
     */
    Optional<ModelGeneration> getActiveModel();
}
