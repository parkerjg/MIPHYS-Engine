# Create the first GitHub repository

These PowerShell commands assume Git for Windows, the downloaded ZIP in your Downloads folder, and a fresh destination outside your WEBWORLD working tree. Use your actual download path if needed.

1. Visit [GitHub’s new repository form](https://github.com/new). Choose the owning account or organization and enter `miphys-engine`. I recommend starting private while the license and bundled-data review are pending. Leave README, .gitignore and license initialization unchecked. Copy the empty repository’s HTTPS URL.
2. Run the following commands. At the prompt, paste the HTTPS URL for the new repository. Check the displayed path, remote and staged file list before continuing.

```powershell
Set-Location -Path $HOME
Expand-Archive -LiteralPath "$HOME\Downloads\MIPHYS_Engine_v0.1.zip" -DestinationPath "$HOME\MIPHYS-v01"
Set-Location -Path "$HOME\MIPHYS-v01\miphys-engine"
Get-Location
git init -b main
git remote add origin (Read-Host "Paste the new GitHub repository HTTPS URL")
git remote -v
git add -- .
git status --short
```

3. Confirm the files include `README.md`, `runtime/`, the two CLI scripts, tests and documentation. The web overlay ZIP, the original source ZIP and the private website directories belong outside this repository. If Git needs an author identity, set your name and email in this repository before committing.

```powershell
git commit -m "Extract MIPHYS Engine v0.1 from HD e69ed53"
git push -u origin main
git tag -a v0.1 -m "MIPHYS Engine v0.1 HD extraction"
git push origin v0.1
git status
```

4. Complete GitHub authentication if prompted. Verify the main branch and v0.1 tag on GitHub. If the destination already contains commits, stop and check the remote and history before proceeding. Avoid force pushing.

For a paper release, review [the source and data inventory](provenance.md), select the approved license and publish a separately tagged release with the applicable validation dataset and instructions. Keep the v0.1 baseline intact.

[GitHub’s instructions for importing an existing local project](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
