# Как опубликовать Dark Carnival на GitHub

Нужны аккаунт GitHub и установленный Git. Команды выполняй в PowerShell
**в корневой папке готового репозитория**, где лежат `README.md`,
`requirements.txt`, `darkcarnival/` и `.github/`. Координатор уже должен создать
локальный Git-репозиторий с первым чистым коммитом.

## Через Git

1. На <https://github.com/new> создай пустой репозиторий **DarkCarnival**.
   Не добавляй README, `.gitignore` или лицензию на сайте. Для открытого проекта
   выбери Public. Скопируй HTTPS URL своего репозитория.
2. Подставь вместо `<user>` свой логин GitHub и выполни по одной строке:

   ```powershell
   git remote add origin https://github.com/<user>/DarkCarnival.git
   git branch -M main
   git push -u origin main
   ```

   Если Git просит вход — авторизуйся через браузер / Git Credential Manager.
   Пароль аккаунта в качестве Git-пароля не используй.
3. Открой файлы на GitHub: в них не должно быть видео, `.venv`, `config.json`
   или личных данных. В Settings → Actions → General убедись, что GitHub Actions
   и используемые actions разрешены политикой репозитория / организации.
4. Создай тег версии и отправь его:

   ```powershell
   git tag v1.2.3
   git push origin v1.2.3
   ```

   В Git Bash / cmd это можно записать одной командой:
   `git tag v1.2.3 && git push origin v1.2.3`.
   В старом Windows PowerShell 5.1 `&&` не поддерживается — используй две строки выше.
5. На вкладке **Actions → Release** дождись выполнения тестов на Python 3.12/3.13
   и сборки exe на Windows. В **Releases → v1.2.3** появятся
   **DarkCarnival.exe** и **DarkCarnival.zip**. Первый запуск workflow не проверен
   заранее: при ошибке открой упавший шаг, исправь причину и выпусти новый тег версии.
6. Скачай оба файла. Проверь свежую распаковку zip и exe на Windows: запуск меню,
   фон, окно-сетку, захват, F8 и завершение. Exe отдельно проверь без Python.
   Только после этого считай релиз проверенным. Exe не подписан; предупреждение
   SmartScreen возможно — не проси пользователей отключать защиту.

В репозитории задано `permissions: contents: write`: workflow может создавать
релиз и загружать файлы через встроенный `GITHUB_TOKEN`. Личный токен не нужен.
Исходный zip создаётся `git archive` из коммита тега, без `.git` и неотслеживаемых
файлов; exe собирается PyInstaller с консолью для журнала и диагностики.
Для следующего релиза коммить изменения и используй новый тег, например `v1.2.3`.

## Через GitHub Desktop — 3 шага

1. **File → Add local repository** → выбери готовую папку DarkCarnival с `.git`.
2. **Publish repository** → имя `DarkCarnival`, выбери видимость → **Publish**; если remote уже настроен, используй **Push origin**.
3. В **Repository → Open in Terminal** выполни `git tag v1.2.3`, затем `git push origin v1.2.3`; результат смотри в **Actions → Release** на GitHub.
