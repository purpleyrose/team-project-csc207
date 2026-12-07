package view;

import interface_adapter.gutenberg_import.ImportController;
import interface_adapter.gutenberg_import.ImportViewModel;
import interface_adapter.gutenberg_search.SearchController;
import interface_adapter.gutenberg_search.SearchViewModel;

import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.DefaultListModel;
import javax.swing.JCheckBox;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.ListCellRenderer;
import javax.swing.ListSelectionModel;
import javax.swing.SwingUtilities;
import java.awt.BorderLayout;
import java.awt.Component;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.GridLayout;
import java.beans.PropertyChangeEvent;
import java.beans.PropertyChangeListener;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * Reusable Gutenberg search/import area intended for the Corpus screen.
 *
 * <p>This panel knows only the Step 1 and Step 2 interface adapters. It does not
 * access HTTP services or the corpus store, and does not depend on PR #52's
 * LoadCorpusPanel. AppBuilder can embed it in the shared Corpus screen later.</p>
 */
public class GutenbergImportPanel extends JPanel {
    private final SearchController searchController;
    private final SearchViewModel searchViewModel;
    private final ImportController importController;
    private final ImportViewModel importViewModel;

    private final JTextField queryField = Theme.field("");
    private final JTextField startYearField = Theme.field("");
    private final JTextField endYearField = Theme.field("");
    private final JCheckBox subjectCheckBox = new JCheckBox("Search by subject");
    private final FlatButton searchButton = new FlatButton("Search", true);
    private final FlatButton importButton = new FlatButton("Import selected book", true);
    private final JLabel searchStatus = Theme.caption("Search by title, author, or subject.");
    private final JLabel importStatus = Theme.caption("Select a plain-text book to import.");
    private final JLabel resultsCount = Theme.caption("No search results yet");
    private final JLabel selectedTitle = Theme.title("No book selected");
    private final JLabel selectedAuthors = Theme.caption("Select a result above to see available formats.");
    private final JTextArea selectedFormats = new JTextArea();
    private final JLabel corpusSummary = Theme.caption("");
    private final DefaultListModel<SearchViewModel.BookResult> resultsModel = new DefaultListModel<>();
    private final JList<SearchViewModel.BookResult> resultsList = new JList<>(resultsModel);

    private final PropertyChangeListener searchListener = this::onSearchStateChanged;
    private final PropertyChangeListener importListener = this::onImportStateChanged;
    private boolean listening;

    /** Constructs the UI with the controllers and view models created by AppBuilder. */
    public GutenbergImportPanel(SearchController searchController,
                                SearchViewModel searchViewModel,
                                ImportController importController,
                                ImportViewModel importViewModel) {
        this.searchController = Objects.requireNonNull(searchController, "searchController");
        this.searchViewModel = Objects.requireNonNull(searchViewModel, "searchViewModel");
        this.importController = Objects.requireNonNull(importController, "importController");
        this.importViewModel = Objects.requireNonNull(importViewModel, "importViewModel");

        setName("gutenbergImportPanel");
        setLayout(new BorderLayout(0, 12));
        setBackground(Theme.BACKGROUND);
        setBorder(BorderFactory.createEmptyBorder(0, 0, 0, 0));
        setPreferredSize(new Dimension(460, 660));

        configureControls();
        add(buildSearchCard(), BorderLayout.NORTH);
        add(buildResultsCard(), BorderLayout.CENTER);
        add(buildSelectionCard(), BorderLayout.SOUTH);

        attachListeners();
        renderSearchState();
        renderImportState();
    }

    private void configureControls() {
        queryField.setName("gutenbergQueryField");
        queryField.setToolTipText("Search books by title or author (or enable subject search).");
        startYearField.setName("gutenbergStartYearField");
        endYearField.setName("gutenbergEndYearField");
        startYearField.setColumns(5);
        endYearField.setColumns(5);
        startYearField.setToolTipText("Earliest author year (optional)");
        endYearField.setToolTipText("Latest author year (optional)");

        subjectCheckBox.setName("gutenbergSubjectCheckBox");
        subjectCheckBox.setOpaque(false);
        subjectCheckBox.setFont(Theme.sans(Font.PLAIN, 13f));
        subjectCheckBox.setForeground(Theme.INK);

        searchButton.setName("gutenbergSearchButton");
        importButton.setName("gutenbergImportButton");
        searchButton.addActionListener(event -> startSearch());
        importButton.addActionListener(event -> startImport());
        queryField.addActionListener(event -> startSearch());
        startYearField.addActionListener(event -> startSearch());
        endYearField.addActionListener(event -> startSearch());

        resultsList.setName("gutenbergResultsList");
        resultsList.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);
        resultsList.setCellRenderer(new BookCellRenderer());
        resultsList.setFixedCellHeight(69);
        resultsList.setBackground(Theme.SURFACE);
        resultsList.addListSelectionListener(event -> {
            if (!event.getValueIsAdjusting()) {
                renderSelection();
            }
        });

        searchStatus.setName("gutenbergSearchStatus");
        importStatus.setName("gutenbergImportStatus");
        corpusSummary.setName("gutenbergCorpusSummary");
        searchStatus.setFont(Theme.sans(Font.PLAIN, 12f));
        importStatus.setFont(Theme.sans(Font.PLAIN, 12f));

        selectedFormats.setEditable(false);
        selectedFormats.setOpaque(false);
        selectedFormats.setBorder(null);
        selectedFormats.setLineWrap(true);
        selectedFormats.setWrapStyleWord(true);
        selectedFormats.setFont(Theme.sans(Font.PLAIN, 12f));
        selectedFormats.setForeground(Theme.MUTED);
        selectedFormats.setFocusable(false);
        selectedFormats.setRows(3);
        selectedFormats.setName("gutenbergSelectedFormats");
    }

    private JPanel buildSearchCard() {
        RoundedPanel card = card();
        card.setLayout(new BoxLayout(card, BoxLayout.Y_AXIS));

        card.add(fullWidth(Theme.title("Project Gutenberg")));
        card.add(Box.createVerticalStrut(4));
        card.add(fullWidth(Theme.caption("Find public-domain books to add to your training corpus.")));
        card.add(Box.createVerticalStrut(16));
        card.add(fullWidth(Theme.overline("Title, author, or subject")));
        card.add(Box.createVerticalStrut(6));

        JPanel queryRow = new JPanel(new BorderLayout(8, 0));
        queryRow.setOpaque(false);
        queryRow.add(queryField, BorderLayout.CENTER);
        queryRow.add(searchButton, BorderLayout.EAST);
        card.add(fullWidth(queryRow));
        card.add(Box.createVerticalStrut(12));

        JPanel filters = new JPanel(new BorderLayout(10, 0));
        filters.setOpaque(false);
        JPanel years = new JPanel(new GridLayout(1, 4, 6, 0));
        years.setOpaque(false);
        JLabel from = Theme.caption("From");
        from.setLabelFor(startYearField);
        JLabel to = Theme.caption("To");
        to.setLabelFor(endYearField);
        years.add(from);
        years.add(startYearField);
        years.add(to);
        years.add(endYearField);
        filters.add(years, BorderLayout.CENTER);
        filters.add(subjectCheckBox, BorderLayout.EAST);
        card.add(fullWidth(filters));
        card.add(Box.createVerticalStrut(7));
        card.add(fullWidth(Theme.caption("Author years are optional; leave blank for any date.")));
        card.add(Box.createVerticalStrut(12));
        card.add(fullWidth(searchStatus));
        return card;
    }

    private JPanel buildResultsCard() {
        RoundedPanel card = card();
        JPanel header = new JPanel(new BorderLayout());
        header.setOpaque(false);
        header.add(Theme.title("Search results"), BorderLayout.WEST);
        header.add(resultsCount, BorderLayout.EAST);
        card.add(header, BorderLayout.NORTH);

        JScrollPane scroll = new JScrollPane(resultsList);
        scroll.setName("gutenbergResultsScroll");
        scroll.setBorder(BorderFactory.createLineBorder(Theme.BORDER));
        scroll.getVerticalScrollBar().setUnitIncrement(16);
        scroll.setPreferredSize(new Dimension(0, 220));
        card.add(scroll, BorderLayout.CENTER);
        return card;
    }

    private JPanel buildSelectionCard() {
        RoundedPanel card = card();
        JPanel contents = new JPanel();
        contents.setOpaque(false);
        contents.setLayout(new BoxLayout(contents, BoxLayout.Y_AXIS));

        contents.add(fullWidth(Theme.overline("Selected book")));
        contents.add(Box.createVerticalStrut(6));
        contents.add(fullWidth(selectedTitle));
        contents.add(Box.createVerticalStrut(3));
        contents.add(fullWidth(selectedAuthors));
        contents.add(Box.createVerticalStrut(6));
        JScrollPane formatScroll = new JScrollPane(selectedFormats);
        formatScroll.setName("gutenbergFormatScroll");
        formatScroll.setBorder(BorderFactory.createLineBorder(Theme.BORDER));
        formatScroll.setPreferredSize(new Dimension(0, 66));
        contents.add(fullWidth(formatScroll));
        contents.add(Box.createVerticalStrut(12));

        JPanel actionRow = new JPanel(new BorderLayout(12, 0));
        actionRow.setOpaque(false);
        actionRow.add(importButton, BorderLayout.EAST);
        contents.add(fullWidth(actionRow));
        contents.add(Box.createVerticalStrut(9));
        contents.add(fullWidth(importStatus));
        contents.add(Box.createVerticalStrut(3));
        contents.add(fullWidth(corpusSummary));
        card.add(contents, BorderLayout.CENTER);
        return card;
    }

    private static RoundedPanel card() {
        RoundedPanel panel = new RoundedPanel(
                new BorderLayout(10, 10), Theme.SURFACE, Theme.BORDER, Theme.CARD_RADIUS);
        panel.setBorder(BorderFactory.createEmptyBorder(16, 16, 16, 16));
        return panel;
    }

    private static <T extends JComponent> T fullWidth(T component) {
        component.setAlignmentX(LEFT_ALIGNMENT);
        component.setMaximumSize(new Dimension(Integer.MAX_VALUE,
                component.getPreferredSize().height));
        return component;
    }

    private void startSearch() {
        Integer start;
        Integer end;
        try {
            start = parseOptionalYear(startYearField.getText());
            end = parseOptionalYear(endYearField.getText());
        } catch (NumberFormatException exception) {
            showLocalSearchError("Enter valid whole numbers for the author years.");
            return;
        }
        if (start != null && end != null && start > end) {
            showLocalSearchError("The start year cannot be later than the end year.");
            return;
        }
        String query = queryField.getText().trim();
        if (query.isEmpty() && start == null && end == null) {
            showLocalSearchError("Enter a search term or an author-year range.");
            return;
        }
        searchController.execute(query, start, end, subjectCheckBox.isSelected());
    }

    private static Integer parseOptionalYear(String rawYear) {
        String trimmed = rawYear.trim();
        return trimmed.isEmpty() ? null : Integer.valueOf(trimmed);
    }

    private void showLocalSearchError(String message) {
        searchStatus.setForeground(Theme.DANGER);
        searchStatus.setText(message);
    }

    private void startImport() {
        SearchViewModel.BookResult selected = resultsList.getSelectedValue();
        if (selected == null || !selected.hasPlainTextFormat()) {
            return;
        }
        importController.execute(
                selected.id(), selected.title(), selected.authors(), selected.formats());
    }

    private void onSearchStateChanged(PropertyChangeEvent event) {
        if ("state".equals(event.getPropertyName())) {
            onEventDispatchThread(this::renderSearchState);
        }
    }

    private void onImportStateChanged(PropertyChangeEvent event) {
        if ("state".equals(event.getPropertyName())) {
            onEventDispatchThread(this::renderImportState);
        }
    }

    private static void onEventDispatchThread(Runnable update) {
        if (SwingUtilities.isEventDispatchThread()) {
            update.run();
        } else {
            SwingUtilities.invokeLater(update);
        }
    }

    private void renderSearchState() {
        SearchViewModel.SearchState state = searchViewModel.getState();
        resultsModel.clear();
        for (SearchViewModel.BookResult book : state.books()) {
            resultsModel.addElement(book);
        }
        resultsCount.setText(state.books().isEmpty() ? "0 books"
                : state.books().size() + (state.books().size() == 1 ? " book" : " books"));
        searchStatus.setText(state.message().isBlank()
                ? "Search by title, author, or subject." : state.message());
        searchStatus.setForeground(state.message().startsWith("Could not")
                || state.message().toLowerCase(Locale.ROOT).contains("error")
                ? Theme.DANGER : Theme.MUTED);
        searchButton.setEnabled(!state.searching());
        queryField.setEnabled(!state.searching());
        startYearField.setEnabled(!state.searching());
        endYearField.setEnabled(!state.searching());
        subjectCheckBox.setEnabled(!state.searching());
        renderSelection();
    }

    private void renderSelection() {
        SearchViewModel.BookResult selected = resultsList.getSelectedValue();
        if (selected == null) {
            selectedTitle.setText("No book selected");
            selectedTitle.setToolTipText(null);
            selectedAuthors.setText("Select a result above to see available formats.");
            selectedFormats.setText("");
        } else {
            selectedTitle.setText(truncate(selected.title(), 58));
            selectedTitle.setToolTipText(selected.title());
            String authorNames = selected.authors().isEmpty()
                    ? "Author unknown" : String.join(", ", selected.authors());
            selectedAuthors.setText(truncate(authorNames, 80) + "  ·  ID " + selected.id());
            selectedAuthors.setToolTipText(authorNames);
            List<String> formats = new ArrayList<>(selected.formats().keySet());
            formats.sort(Comparator.naturalOrder());
            selectedFormats.setText("Available formats: " + (formats.isEmpty()
                    ? "None" : String.join(", ", formats)));
            if (!selected.hasPlainTextFormat()) {
                selectedFormats.setText(selectedFormats.getText()
                        + "\nNo plain-text format is available for importing.");
            }
        }
        importButton.setEnabled(selected != null && selected.hasPlainTextFormat()
                && !importViewModel.getState().importing());
    }

    private void renderImportState() {
        ImportViewModel.ImportState state = importViewModel.getState();
        importStatus.setText(state.message().isBlank()
                ? "Select a plain-text book to import." : state.message());
        importStatus.setForeground(switch (state.status()) {
            case SUCCESS -> Theme.SUCCESS;
            case ERROR -> Theme.DANGER;
            default -> Theme.MUTED;
        });
        ImportViewModel.ImportResult result = state.result();
        if (result != null && state.successful()) {
            corpusSummary.setText(result.sourceCount() + " sources · "
                    + result.corpusTextLength() + " characters · "
                    + (result.readyForTraining() ? "Ready for training" : "More text needed"));
        }
        renderSelection();
    }

    private static String truncate(String value, int maxCharacters) {
        return value.length() <= maxCharacters ? value
                : value.substring(0, Math.max(0, maxCharacters - 1)) + "…";
    }

    private void attachListeners() {
        if (!listening) {
            searchViewModel.addPropertyChangeListener(searchListener);
            importViewModel.addPropertyChangeListener(importListener);
            listening = true;
        }
    }

    @Override
    public void addNotify() {
        super.addNotify();
        attachListeners();
        renderSearchState();
        renderImportState();
    }

    @Override
    public void removeNotify() {
        if (listening) {
            searchViewModel.removePropertyChangeListener(searchListener);
            importViewModel.removePropertyChangeListener(importListener);
            listening = false;
        }
        super.removeNotify();
    }

    /** Two-line renderer; always uses plain text so book titles cannot inject HTML. */
    private static final class BookCellRenderer extends JPanel
            implements ListCellRenderer<SearchViewModel.BookResult> {
        private final JLabel title = new JLabel();
        private final JLabel detail = new JLabel();

        private BookCellRenderer() {
            super(new BorderLayout(0, 3));
            setBorder(BorderFactory.createEmptyBorder(7, 10, 7, 10));
            title.setFont(Theme.sans(Font.BOLD, 13f));
            detail.setFont(Theme.sans(Font.PLAIN, 12f));
            add(title, BorderLayout.NORTH);
            add(detail, BorderLayout.SOUTH);
        }

        @Override
        public Component getListCellRendererComponent(JList<? extends SearchViewModel.BookResult> list,
                                                      SearchViewModel.BookResult book,
                                                      int index, boolean selected, boolean focused) {
            String authors = book.authors().isEmpty()
                    ? "Author unknown" : String.join(", ", book.authors());
            title.setText(truncate(book.title(), 55));
            detail.setText(truncate(authors, 46) + (book.hasPlainTextFormat()
                    ? "  ·  Plain text" : "  ·  No plain text"));
            setBackground(selected ? Theme.ACCENT_SOFT : Theme.SURFACE);
            title.setForeground(Theme.INK);
            detail.setForeground(Theme.MUTED);
            return this;
        }
    }
}
