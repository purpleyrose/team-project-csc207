package interface_adapter.load_corpus;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import use_case.load_corpus.LoadCorpusInputBoundary;

/**
 * Tests for {@link LoadCorpusController}.
 */
public class LoadCorpusControllerTest {
    /**
     * Checks that the controller forwards the selected file paths in order.
     */
    @Test
    void passesSelectedPathsToUseCaseInOrder() {
        List<Path> selectedPaths = List.of(Path.of("first.txt"), Path.of("second.txt"));
        List<Path> receivedPaths = new ArrayList<>();

        LoadCorpusInputBoundary fakeInteractor =
                inputData -> receivedPaths.addAll(inputData.getPaths());

        LoadCorpusController controller = new LoadCorpusController(fakeInteractor);
        controller.execute(selectedPaths);

        assertEquals(selectedPaths, receivedPaths);
    }
}
