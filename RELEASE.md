# Release Checklist

This file describes the steps to create and publish a release for the Driver Drowsiness Detection project.

## 1. Prepare the repository
- Ensure the working tree is clean:
  ```powershell
  git status
  ```
- Update `README.md` or any release notes with the latest changes.
- Commit any outstanding fixes or documentation updates.

## 2. Build the release package
- Run the package helper:
  ```powershell
  .\package.bat
  ```
- Verify the generated ZIP file exists in `dist\`.
- Confirm the package contains the expected files and folders.

## 3. Verify essential files
- `README.md` is up to date.
- `requirements.txt` is correct.
- `models/eye_model.h5` and `models/yawn_model.h5` are present if you want to distribute the prebuilt model package.
- `deploy.bat` and `package.bat` are included.

## 4. Tag the release
- Create a git tag for the release version, for example:
  ```powershell
  git tag -a v1.0.0 -m "Release v1.0.0"
  git push origin v1.0.0
  ```

## 5. Publish on GitHub
### Manual upload
1. Open your GitHub repository.
2. Go to **Releases** > **Draft a new release**.
3. Choose the tag created above or create a new one.
4. Upload the zip file from the `dist\` folder.
5. Add release notes and publish.

### GitHub CLI
```powershell
gh release create v1.0.0 dist\driver-drowsiness-*.zip --title "Driver Drowsiness 1.0" --notes "Windows deployment package"
```

## 6. Post-release
- Optionally update `CHANGELOG.md` or `RELEASE.md` with completed release notes.
- Merge the release branch into `main` if using a branch-based workflow.
- Close any release-related issues.
