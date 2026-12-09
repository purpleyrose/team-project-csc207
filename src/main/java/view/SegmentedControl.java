package view;

import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.GridLayout;
import java.awt.RenderingHints;
import javax.swing.BorderFactory;
import javax.swing.ButtonGroup;
import javax.swing.JToggleButton;

/**
 * A row of options in a rounded grey track, where exactly one option is selected: the
 * segmented control from the Figma mockup. The selected option is drawn as a white
 * rounded "pill" with bold dark text; the others are grey text on the track.
 *
 * <p>Each option is a {@link JToggleButton}, so it can be clicked, selected in code and
 * found in tests like any other toggle button. All options get the same width.</p>
 */
public final class SegmentedControl extends RoundedPanel {

    /** Space between the track's edge and the options, in pixels. */
    private static final int TRACK_PADDING = 3;

    /** Makes sure only one option is selected at a time. */
    private final ButtonGroup group = new ButtonGroup();

    /**
     * Creates an empty control.
     *
     * @param track the colour of the track behind the options; pick one a little darker than
     *              what the control sits on, so the white selected option stands out
     */
    public SegmentedControl(Color track) {
        super(new GridLayout(1, 0, TRACK_PADDING, 0), track, null, Theme.CONTROL_RADIUS);
        setBorder(BorderFactory.createEmptyBorder(
                TRACK_PADDING, TRACK_PADDING, TRACK_PADDING, TRACK_PADDING));
    }

    /**
     * Adds an option at the end of the row. The first option added starts selected.
     *
     * @param text     the option's label
     * @param onSelect what to do when the user selects this option
     * @return the option's button, for selecting or disabling it later
     */
    public JToggleButton addOption(String text, Runnable onSelect) {
        Segment option = new Segment(text);
        option.addActionListener(event -> onSelect.run());
        group.add(option);
        if (group.getButtonCount() == 1) {
            option.setSelected(true);
        }
        add(option);
        revalidate();
        return option;
    }

    /** One option: plain grey text, or a white rounded pill when selected. */
    private static final class Segment extends JToggleButton {

        /**
         * Creates an option.
         *
         * @param text the label
         */
        private Segment(String text) {
            super(text);
            setFont(Theme.sans(Font.BOLD, 13f));
            setContentAreaFilled(false);
            setFocusPainted(false);
            setBorderPainted(false);
            setOpaque(false);
            setBorder(BorderFactory.createEmptyBorder(7, 16, 7, 16));
        }

        /**
         * Paints a white rounded background when selected, and picks the text colour.
         *
         * @param g the graphics context
         */
        @Override
        protected void paintComponent(Graphics g) {
            if (isSelected()) {
                Graphics2D g2 = (Graphics2D) g.create();
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING,
                        RenderingHints.VALUE_ANTIALIAS_ON);
                g2.setColor(Theme.SURFACE);
                g2.fillRoundRect(0, 0, getWidth() - 1, getHeight() - 1, 12, 12);
                g2.setColor(Theme.BORDER);
                g2.drawRoundRect(0, 0, getWidth() - 1, getHeight() - 1, 12, 12);
                g2.dispose();
            }
            setForeground(isSelected() ? Theme.INK : Theme.MUTED);
            super.paintComponent(g);
        }
    }
}
