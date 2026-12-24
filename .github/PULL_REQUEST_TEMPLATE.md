## Summary
Briefly describe the changes and why they are needed.

## Type
- [ ] Bug fix
- [ ] New feature
- [ ] Performance
- [ ] Documentation / repo maintenance
- [ ] Refactoring (no behavior change)

## Testing
Commands and results:
```powershell
python -m unittest discover -s tests -v
```
- [ ] Tests pass
- [ ] Tested on a real game / recording (if applicable): language, resolution, window mode

## Screenshots
Before / after — if UI or overlay changed.

## Safety checklist
- [ ] No game memory reading, DLL injection, auto-clicks or key sending
- [ ] Screen capture is limited to the Dota 2 area while it is focused
- [ ] Mouse lock stays optional, with F8, a 30 s limit and watchdog
- [ ] No secrets, personal paths, local videos or configs added
