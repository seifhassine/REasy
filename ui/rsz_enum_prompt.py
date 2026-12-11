from utils.rsz_game import infer_registry_game

from PySide6.QtWidgets import QMessageBox



class RszEnumPromptController:
    """Handles RSZ registry/enums mismatch prompting flow."""

    @classmethod
    def infer_game_version(cls, json_path: str):
        return infer_registry_game(json_path)

    @classmethod
    def maybe_prompt_for_loaded_rsz(cls, app):
        json_path = app.settings.get("rcol_json_path", "")
        current = app.settings.get("game_version", "RE4")
        current_signature = f"{json_path}|{current}"

        if not json_path or app.settings.get("enum_prompt_checked_json_path") == current_signature:
            return

        expected = cls.infer_game_version(json_path)
        if expected and expected != current:
            ans = QMessageBox.question(
                app,
                "Enum Mismatch Detected",
                (
                    f"The selected type registry appears to be for {expected}, "
                    f"but enums are set to {current}.\n\n"
                    f"Switch enums to {expected}?"
                ),
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans == QMessageBox.Yes:
                app.settings["game_version"] = expected
                app.update_from_app_settings()
                current = expected

        app.settings["enum_prompt_checked_json_path"] = f"{json_path}|{current}"
        app.save_settings()
