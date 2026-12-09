package app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

import entities.Corpus;
import entities.GutenbergBook;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_import.ImportCorpusDataAccessInterface;

class GutenbergPanelFactoryTest {
    @Test
    void wiresThePanelAndReturnsTheImportViewModel() throws Exception {
        ImportCorpusDataAccessInterface store = new ImportCorpusDataAccessInterface() {
            private Corpus corpus = new Corpus(List.of());

            @Override
            public Corpus getCorpus() {
                return corpus;
            }

            @Override
            public void setActiveCorpus(Corpus next) {
                corpus = next;
            }
        };

        AtomicReference<GutenbergPanelFactory.Components> created = new AtomicReference<>();
        SwingUtilities.invokeAndWait(() -> created.set(GutenbergPanelFactory.create(
                (query, start, end, subject) -> List.of(new GutenbergBook(
                        123, "Sample", List.of("Author"),
                        Map.of("text/plain; charset=utf-8", "https://example.invalid/book.txt"))),
                book -> "Some example training text",
                store)));
        assertNotNull(created.get().panel());
        assertNotNull(created.get().importViewModel());
        assertEquals("gutenbergImportPanel", created.get().panel().getName());
    }
}
