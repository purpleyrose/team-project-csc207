package view;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.GutenbergBook;
import interface_adapter.gutenberg_import.ImportController;
import interface_adapter.gutenberg_import.ImportPresenter;
import interface_adapter.gutenberg_import.ImportViewModel;
import interface_adapter.gutenberg_search.SearchController;
import interface_adapter.gutenberg_search.SearchPresenter;
import interface_adapter.gutenberg_search.SearchViewModel;
import java.awt.Component;
import java.awt.Container;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_import.ImportOutputData;
import use_case.gutenberg_search.SearchInputData;

class GutenbergImportPanelTest {
    private static final SearchViewModel.BookResult TEXT_BOOK =
            new SearchViewModel.BookResult(1080, "A Modest Proposal", List.of("Jonathan Swift"),
                    Map.of("text/plain; charset=utf-8", "https://example.invalid/1080.txt",
                            "application/epub+zip", "https://example.invalid/1080.epub"));
    private static final SearchViewModel.BookResult EPUB_ONLY =
            new SearchViewModel.BookResult(99, "No Text Edition", List.of("Some Author"),
                    Map.of("application/epub+zip", "https://example.invalid/99.epub"));

    private static Fixture fixture() {
        SearchViewModel search = new SearchViewModel();
        ImportViewModel imports = new ImportViewModel();
        GutenbergImportPanel panel = new GutenbergImportPanel(
                new SearchController(data -> { }, search), search,
                new ImportController(data -> { }, imports), imports);
        return new Fixture(search, imports, panel);
    }

    @Test
    void importButtonRequiresSelectedPlainTextEdition() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            Fixture fixture = fixture();
            JButton importButton = find(fixture.panel, "gutenbergImportButton", JButton.class);
            JList<?> results = find(fixture.panel, "gutenbergResultsList", JList.class);
            assertFalse(importButton.isEnabled());

            fixture.search.showResults(List.of(EPUB_ONLY, TEXT_BOOK));
            results.setSelectedIndex(0);
            assertFalse(importButton.isEnabled());
            results.setSelectedIndex(1);
            assertTrue(importButton.isEnabled());
            assertTrue(find(fixture.panel, "gutenbergSelectedFormats", javax.swing.JTextArea.class)
                    .getText().contains("text/plain"));
        });
    }

    @Test
    void validatesYearInputsWithoutCallingController() throws Exception {
        AtomicInteger calls = new AtomicInteger();
        SwingUtilities.invokeAndWait(() -> {
            SearchViewModel search = new SearchViewModel();
            ImportViewModel imports = new ImportViewModel();
            GutenbergImportPanel panel = new GutenbergImportPanel(
                    new SearchController(data -> calls.incrementAndGet(), search), search,
                    new ImportController(data -> { }, imports), imports);
            JTextField query = find(panel, "gutenbergQueryField", JTextField.class);
            JTextField start = find(panel, "gutenbergStartYearField", JTextField.class);
            final JTextField end = find(panel, "gutenbergEndYearField", JTextField.class);
            JButton searchButton = find(panel, "gutenbergSearchButton", JButton.class);
            final JLabel feedback = find(panel, "gutenbergSearchStatus", JLabel.class);

            query.setText("Swift");
            start.setText("wrong");
            searchButton.doClick();
            assertTrue(feedback.getText().contains("whole numbers"));
            start.setText("1800");
            end.setText("1500");
            searchButton.doClick();
            assertTrue(feedback.getText().contains("later"));
        });
        assertEquals(0, calls.get());
    }

    @Test
    void searchForwardsFiltersAndSubjectMode() throws Exception {
        AtomicReference<SearchInputData> received = new AtomicReference<>();
        CountDownLatch called = new CountDownLatch(1);
        SwingUtilities.invokeAndWait(() -> {
            SearchViewModel search = new SearchViewModel();
            ImportViewModel imports = new ImportViewModel();
            GutenbergImportPanel panel = new GutenbergImportPanel(
                    new SearchController(data -> {
                        received.set(data);
                        called.countDown();
                        new SearchPresenter(search).prepareSuccessView(
                                new use_case.gutenberg_search.SearchOutputData(List.of()));
                    }, search), search,
                    new ImportController(data -> { }, imports), imports);
            find(panel, "gutenbergQueryField", JTextField.class).setText("Elizabethan");
            find(panel, "gutenbergStartYearField", JTextField.class).setText("1500");
            find(panel, "gutenbergEndYearField", JTextField.class).setText("1750");
            find(panel, "gutenbergSubjectCheckBox", JCheckBox.class).setSelected(true);
            find(panel, "gutenbergSearchButton", JButton.class).doClick();
        });
        assertTrue(called.await(5, TimeUnit.SECONDS));
        assertEquals("Elizabethan", received.get().getQuery());
        assertEquals(1500, received.get().getAuthorYearStart());
        assertEquals(1750, received.get().getAuthorYearEnd());
        assertTrue(received.get().isBySubject());
    }

    @Test
    void importingSelectedResultPreservesFullBookMetadata() throws Exception {
        AtomicReference<GutenbergBook> received = new AtomicReference<>();
        CountDownLatch called = new CountDownLatch(1);
        ImportViewModel imports = new ImportViewModel();
        SearchViewModel search = new SearchViewModel();
        GutenbergImportPanel panel = new GutenbergImportPanel(
                new SearchController(data -> { }, search), search,
                new ImportController(data -> {
                    received.set(data.getBook());
                    new ImportPresenter(imports).prepareSuccessView(new ImportOutputData(
                            data.getBook().getId(), data.getBook().getTitle(), 19495, 27000,
                            2, true));
                    called.countDown();
                }, imports), imports);

        SwingUtilities.invokeAndWait(() -> {
            search.showResults(List.of(TEXT_BOOK));
            find(panel, "gutenbergResultsList", JList.class).setSelectedIndex(0);
            find(panel, "gutenbergImportButton", JButton.class).doClick();
        });
        assertTrue(called.await(5, TimeUnit.SECONDS));
        SwingUtilities.invokeAndWait(() -> {
            assertEquals(1080, received.get().getId());
            assertEquals(List.of("Jonathan Swift"), received.get().getAuthors());
            assertEquals(TEXT_BOOK.formats(), received.get().getFormats());
            assertTrue(find(panel, "gutenbergCorpusSummary", JLabel.class)
                    .getText().contains("Ready for training"));
        });
    }

    @Test
    void searchErrorsAreShownAndResultsCleared() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            Fixture fixture = fixture();
            fixture.search.showResults(List.of(TEXT_BOOK));
            assertEquals(1,
                    find(fixture.panel, "gutenbergResultsList", JList.class).getModel().getSize());
            fixture.search.showError("Could not contact Gutendex");
            assertEquals(0,
                    find(fixture.panel, "gutenbergResultsList", JList.class).getModel().getSize());
            assertTrue(find(fixture.panel, "gutenbergSearchStatus", JLabel.class)
                    .getText().contains("Could not contact"));
            assertFalse(find(fixture.panel, "gutenbergImportButton", JButton.class).isEnabled());
        });
    }

    private record Fixture(SearchViewModel search, ImportViewModel imports,
                           GutenbergImportPanel panel) {}

    @SuppressWarnings("unchecked")
    private static <T extends Component> T find(
            Container root,
            String name,
            Class<T> type) {

        T result = findOrNull(root, name, type);

        return java.util.Objects.requireNonNull(
                result,
                "Could not find Swing component: " + name
        );
    }

    private static <T extends Component> T findOrNull(
            Container root,
            String name,
            Class<T> type) {

        for (Component component : root.getComponents()) {
            if (name.equals(component.getName())) {
                return type.cast(component);
            }

            if (component instanceof Container child) {
                T match = findOrNull(child, name, type);

                if (match != null) {
                    return match;
                }
            }
        }

        return null;
    }
}
