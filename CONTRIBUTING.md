# Contributing to PufferLib-IsaacLab Sim2Sim Transfer

Thank you for your interest in contributing to this project!

## Development Setup

1. Fork the repository
2. Clone your fork: `git clone <your-fork-url>`
3. Set up the development environment: `mise run setup`
4. Create a new branch: `git checkout -b feature-name`

## Code Style

- Follow PEP 8 for Python code
- Use type hints where appropriate
- Add docstrings to all public functions
- Keep functions small and focused

## Testing

Before submitting a PR, ensure:
- All tests pass: `mise run test-cartpole`
- The sim2sim pipeline works: `mise run sim2sim`
- Code is formatted properly

## Adding New Environments

When adding a new environment:

1. Create environment wrappers in `envs/<env_name>_puffer/` and `envs/<env_name>_isaac/`
2. Follow the three-layer architecture pattern
3. Add configuration in `configs/joint_mappings/`
4. Document physics parameter differences
5. Add tests and mise tasks

## Pull Request Process

1. Update the README.md with details of changes if needed
2. Ensure all tests pass
3. Update documentation if you're adding features
4. Submit PR with clear description of changes

## Project Structure

Follow the established monorepo structure:
- `libs/` - Shared libraries and adapters
- `envs/` - Environment wrappers
- `training/` - Training and evaluation scripts
- `configs/` - Configuration files

## Questions?

Feel free to open an issue for questions or discussions!