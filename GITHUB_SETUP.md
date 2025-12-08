# GitHub Integration Setup Guide

## ✅ What's Already Prepared

1. **GitHub Actions Workflow** (`.github/workflows/sync-to-hf.yml`)
   - Automatically syncs to Hugging Face Space on every push to `main`
   - Can be triggered manually via GitHub Actions UI

2. **Setup Script** (`setup_github_sync.sh`)
   - Helper script to add GitHub remote
   - Configures dual-push setup

## 📋 Steps to Complete Setup

### Step 1: Create GitHub Repository
1. Go to https://github.com/new
2. Repository name: `NeuroSAM3` (or your preferred name)
3. Description: "Medical Image Segmentation using SAM 3"
4. Choose Public or Private
5. **Don't** initialize with README, .gitignore, or license (we already have these)
6. Click "Create repository"

### Step 2: Add GitHub Remote
Once you have the GitHub repository URL, run:

```bash
cd /Users/matheusrech/colab/NeuroSAM3
./setup_github_sync.sh https://github.com/YOUR_USERNAME/NeuroSAM3.git
```

Or manually:
```bash
git remote add github https://github.com/YOUR_USERNAME/NeuroSAM3.git
```

### Step 3: Push to GitHub
```bash
git push github main
```

### Step 4: Set Up GitHub Actions Secret
1. Go to your GitHub repository: `https://github.com/YOUR_USERNAME/NeuroSAM3`
2. Navigate to: **Settings** → **Secrets and variables** → **Actions**
3. Click **New repository secret**
4. Name: `HF_TOKEN`
5. Value: Your Hugging Face token (get it from https://huggingface.co/settings/tokens)
6. Click **Add secret**

### Step 5: Verify GitHub Actions
1. Go to **Actions** tab in your GitHub repository
2. You should see the workflow run after pushing
3. Check that it successfully pushes to Hugging Face Space

## 🔄 How It Works

### Automatic Sync
- Every push to `main` branch on GitHub triggers the workflow
- Workflow automatically pushes to Hugging Face Space
- Your Space stays in sync with GitHub automatically

### Manual Push (Both Remotes)
```bash
# Push to both remotes
git push origin main    # Hugging Face Space
git push github main   # GitHub

# Or use the alias (after setup):
git pushall
```

### Push to GitHub Only
```bash
git push github main
# GitHub Actions will automatically sync to Hugging Face
```

## 📝 Current Remotes

After setup, you'll have:
- `origin` → Hugging Face Space (`https://huggingface.co/spaces/mmrech/NeuroSAM3`)
- `github` → GitHub repository (`https://github.com/YOUR_USERNAME/NeuroSAM3`)

## ✅ Verification

After setup, verify with:
```bash
git remote -v
```

You should see both remotes configured.

