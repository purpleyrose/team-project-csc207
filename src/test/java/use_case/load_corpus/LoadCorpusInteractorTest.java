package use_case.load_corpus;

import static org.junit.jupiter.api.Assertions.assertEquals;

import data_access.InMemoryCorpusStore;
import entities.Corpus;
import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Tests for {@link LoadCorpusInteractor}. */
public class LoadCorpusInteractorTest {
    private final Path firstFile = Paths.get("first.txt");
    private final Path secondFile = Paths.get("second.txt");
    private final Path missingFile = Paths.get("missing.txt");
    private final Path shortFile = Paths.get("short.txt");

    private final InMemoryCorpusStore store = new InMemoryCorpusStore();
    private final FakePresenter presenter = new FakePresenter();
    private final LoadCorpusInteractor interactor = new LoadCorpusInteractor(new FakeReader(),
            store, presenter, 20);

    /**
     * Checks that two files can meet the minimum length together.
     */
    @Test
    void savesCorpusWhenCombinedTextIsLongEnough() {
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));

        assertEquals("First corpus\nSecond corpus", store.getCorpus().getFullText());
        assertEquals(2, presenter.outputData.getFileCount());
        assertEquals(26, presenter.outputData.getTextLength());
    }

    /**
     * Checks that a short file is rejected when the corpus is empty.
     */
    @Test
    void rejectsShortFileCorpusIsEmpty() {
        Corpus previousCorpus = store.getCorpus();

        interactor.execute(new LoadCorpusInputData(List.of(shortFile)));

        assertEquals(previousCorpus, store.getCorpus());
        assertEquals("The corpus must contain nonblank text and be at least 20 characters long.",
                presenter.error);
    }

    @Test
    void addsShortFileWhenCombinedCorpusIsLongEnough() {
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));
        interactor.execute(new LoadCorpusInputData(List.of(shortFile)));

        assertEquals("First corpus\nSecond corpus\nHi", store.getCorpus().getFullText());
        assertEquals(3, presenter.outputData.getFileCount());
    }

    /**
     * Checks that a read error leaves the previous corpus in place.
     */
    @Test
    void keepsPreviousCorpusWhenFileCannotBeRead() {
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));
        Corpus previousCorpus = store.getCorpus();

        interactor.execute(new LoadCorpusInputData(List.of(firstFile, missingFile)));

        assertEquals(previousCorpus, store.getCorpus());
        assertEquals("Could not read missing.txt.", presenter.error);
    }

    /**
     * Checks that a removed file stays in history and can be added back one.
     */
    @Test
    void canRemoveAndReAddFileFromHistory() {
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));

        interactor.execute(new LoadCorpusInputData(0));

        assertEquals(List.of("second.txt"), presenter.outputData.getSourceNames());
        assertEquals("Second corpus", store.getCorpus().getFullText());
        assertEquals(2, presenter.outputData.getUploadHistory().size());

        Path savedPath = presenter.outputData.getUploadHistory().get(0).getPath();
        interactor.execute(new LoadCorpusInputData(List.of(savedPath)));

        assertEquals(List.of("second.txt", "first.txt"), presenter.outputData.getSourceNames());
        assertEquals("Second corpus\nFirst corpus", store.getCorpus().getFullText());
        assertEquals(2, presenter.outputData.getUploadHistory().size());
    }

    /**
     * Checks that selecting an already-active file leaves the corpus unchanged.
     */
    @Test
    void reportDuplicateFileWithoutChangingCorpus() {
        interactor.execute(new LoadCorpusInputData(List.of(firstFile, secondFile)));
        Corpus previousCorpus = store.getCorpus();

        interactor.execute(new LoadCorpusInputData(List.of(firstFile)));

        assertEquals(previousCorpus, store.getCorpus());
        assertEquals("Those files are already in the corpus", presenter.error);
    }

    private class FakeReader implements CorpusFileReader {

        @Override
        public String readFile(Path path) throws IOException {
            Path normalizedPath = path.toAbsolutePath().normalize();
            if (normalizedPath.equals(firstFile.toAbsolutePath().normalize())) {
                return "First corpus";
            }

            if (normalizedPath.equals(secondFile.toAbsolutePath().normalize())) {
                return "Second corpus";
            }

            if (normalizedPath.equals(shortFile.toAbsolutePath().normalize())) {
                return "Hi";
            }

            throw new IOException("File could not be read.");
        }
    }

    private static class FakePresenter implements LoadCorpusOutputBoundary {
        private LoadCorpusOutputData outputData;
        private String error;

        @Override
        public void prepareSuccessView(LoadCorpusOutputData outputData) {
            this.outputData = outputData;
        }

        @Override
        public void prepareFailView(String error) {
            this.error = error;
        }
    }
}
