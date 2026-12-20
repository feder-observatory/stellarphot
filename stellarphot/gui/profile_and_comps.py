import ipywidgets as ipw

from stellarphot.gui.comparison_functions import ComparisonViewer
from stellarphot.gui.seeing_profile_functions import SeeingProfileWidget

__all__ = ["ComparisonAndSeeing"]


class ComparisonAndSeeing(ipw.VBox):
    """
    Combined viewer for seeing profile and comparison stars.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seeing = SeeingProfileWidget()
        self.comparison = ComparisonViewer()
        self.tabs = ipw.Tab(
            children=[self.seeing.box, self.comparison.box],
            titles=["Seeing Profile", "Comparison Stars"],
        )
        self.children = [self.tabs]
        self.tabs.observe(self._recheck_saturation, "selected_index")
        self.comparison.fits_file.file_chooser.observe(
            self._make_observer(
                self.comparison.fits_file.file_chooser,
                self.seeing.fits_file.file_chooser,
            ),
            "_value",
        )
        self.seeing.fits_file.file_chooser.observe(
            self._make_observer(
                self.seeing.fits_file.file_chooser,
                self.comparison.fits_file.file_chooser,
            ),
            "_value",
        )

    def _recheck_saturation(self, change):
        # The camera is saved on the seeing profile tab, usually after the
        # comparison candidates have been found, so check them against it
        # when the comparison tab is opened.
        if change["new"] == self.tabs.children.index(self.comparison.box):
            self.comparison.recheck_saturation()

    @staticmethod
    def _make_observer(source, target):
        def observer(_):
            target.value = source._value

        return observer
