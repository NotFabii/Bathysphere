"""Everything is in pyproject.toml. This only marks wheels that contain the compiled simulator as made for one platform."""
import glob

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        if glob.glob("bathysphere/lib/*bathysphere_sim.*"):
            self.root_is_pure = False

    def get_tag(self):
        tag = super().get_tag()
        return tag if self.root_is_pure else ("py3", "none", tag[2])      # one wheel for all Python versions


setup(cmdclass={"bdist_wheel": PlatformWheel})
