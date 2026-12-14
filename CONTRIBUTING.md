# Contributing to ContentEngineAI

We welcome contributions! This guide will help you get started with contributing to ContentEngineAI. Coding agents follow the same rules, condensed in [AGENTS.md](AGENTS.md).

## Getting Started

### Prerequisites

- Python 3.12+
- Poetry for dependency management
- FFmpeg installed and in your PATH
- Git for version control

### Development Setup

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/your-username/ContentEngineAI.git
   cd ContentEngineAI
   ```

3. Install development dependencies:
   ```bash
   poetry install
   poetry run playwright install
   ```

4. Install pre-commit hooks:
   ```bash
   make install-dev
   make pre-commit
   ```

## Development Workflow

ContentEngineAI follows **GitHub Flow** - a simple, branch-based workflow perfect for teams and projects that deploy regularly.

### GitHub Flow Process

1. **Create a branch** from `main` for your feature or bug fix:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feature/your-feature-name
   ```

   **Branch naming conventions:**
   - `feature/` - New features
   - `bugfix/` - Bug fixes
   - `hotfix/` - Critical fixes
   - `docs/` - Documentation updates

2. **Make your changes** following our code style guidelines

3. **Test thoroughly** - ensure all checks pass:
   ```bash
   make lint
   make test
   make security
   ```

4. **Commit regularly** with clear, descriptive messages:
   ```bash
   git add .
   git commit -m "Add subtitle animation controls"
   ```

5. **Push your branch** and create a Pull Request:
   ```bash
   git push origin feature/your-feature-name
   ```

6. **Open a Pull Request** on GitHub targeting the `main` branch

7. **Collaborate** - respond to feedback and make additional commits as needed

8. **Merge** - once approved, your PR will be merged via squash merge for clean history

### Code Style Guidelines

**📖 Complete guide**: [Linting](docs/linting.md)

```bash
make lint          # Run all linting checks (7 tools)
make lint-fix      # Auto-fix issues
```

#### Code Standards
- **Naming Conventions**:
  - Variables/functions: `snake_case`
  - Classes/exceptions: `PascalCase`
  - Constants: `UPPER_CASE`
  - Descriptive, context-rich names

- **Type Annotations**: Use modern Python typing (`dict[str, Any]`, `| None`, union `|` syntax)
- **Error Handling**: Specific exceptions, structured logging, graceful degradation
- **Async Operations**: Use `asyncio.gather()`, semaphores for rate limiting, context managers
- **Documentation**: Comprehensive docstrings for public functions, type hints for all parameters/returns

### Testing

**📖 Complete testing guide**: [Testing](docs/testing.md)

```bash
make test          # Run all tests with coverage
```

## Submitting Changes

### Pull Request Process

1. Push your branch to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

2. Open a Pull Request against the main repository's `main` branch

3. Ensure your PR:
   - Has a clear title and description
   - References any related issues
   - Passes all CI checks
   - Includes tests for new functionality
   - Updates documentation if needed
   - Is its own release: it bumps the version in `pyproject.toml` and moves its CHANGELOG entries under a dated heading for that version, per [docs/versioning.md](docs/versioning.md). `make release-check` checks this; CI tags and publishes the release after the merge

### Pull Request Guidelines

- **Title**: Imperative mood, short and plain ("Add subtitle animation controls"), no type prefix
- **Description**: Explain what changes you made and why
- **Testing**: Describe how you tested your changes
- **Documentation**: Update relevant documentation files; [the documentation map](docs/README.md) says where each kind belongs

### Definition of done

A pull request is done when the code, its tests and the docs it changes land together. The docs a change touches:

| Change | Update in the same pull request |
|---|---|
| A CLI flag added or changed | `docs/reference/<module>.md` and the requirement |
| A config key added, changed or removed | `docs/reference/configuration.md` and the requirement; a removed key is a breaking change (minor release, `**Breaking**:` entry) |
| Behaviour changed | The requirement's statement or status in `docs/requirements/<area>.md` |
| A planned feature is built behind an off switch | Its design doc to `Held` with an `As built` section, its requirements to `held` |
| A planned or held feature ships | Its design doc to `Implemented`, its requirements to `shipped` |
| A defect fixed | An entry in `docs/notes/<module>.md` (what broke, why it was invisible, what catches it) and a test citing the requirement |
| A choice between real alternatives | A decision record in `docs/decisions/` |
| A task or concept changed | The page in `docs/guides/` or `docs/explanation/` |
| Every pull request | Version bump and a dated CHANGELOG heading (`make release-check`) |

Cite the requirement ids in the pull request (the template asks), and in a test with `@pytest.mark.req("REQ-...")`.

`make check-docs` checks the part of this a script can see, and the `docs-check` CI job runs it on every pull request: a design doc's status agrees with its requirements and with its row in the design index, every issue a `planned` requirement's status or a `partial` requirement's `Gap:` line cites is linked from a roadmap item, every requirement id the pull request cites exists, and a changed CLI flag or config key comes with its page. A change that needs no doc update says `Docs: none` and why in the description. The docs tests also refuse a CLI flag with no row on its reference page, a row for a flag no parser declares, and a new config key that no page in `docs/reference/` names.

A pull request that touches only documentation runs the tests that read the docs (`make test-docs`) instead of the full suite. A new test that reads the docs belongs in that target's list, and a data file only those tests read goes in `tests/docs/` as a `.txt` file so changing it still counts as documentation. After a merge, CI skips the suite on `main` when the merged tree is the one the pull request's test job already passed, so keep a branch current with `main` before merging to get that.

### Documentation

- Put extended documentation in `docs/`; [the documentation map](docs/README.md) says which folder holds what.
- Update the docs in the same pull request as the code, including the requirement the change affects.
- Write GitHub-Flavored Markdown, with relative links between docs.
- Give code examples their context and the output they produce.
- Keep the README to the project's purpose, key features, a quick start and links to the detailed docs.
- Follow Keep a Changelog for `CHANGELOG.md`. Besides its standard sections, the file uses Documentation, Dependencies and Notes.
- Keep the root community files: README, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, CHANGELOG and LICENSE.

### Code Review Process

1. Maintainers will review your PR
2. Address any feedback or requested changes
3. Once approved, your PR will be merged

## Project Architecture

### Key Components
- `src/video/producer/`: Main pipeline orchestrator (modular package)
- `src/video/assembler/`: FFmpeg-based video assembly (modular package)
- `src/ai/script_generator.py`: LLM-powered script generation
- `src/scraper/`: **Multi-platform e-commerce scraping architecture**
  - `src/scraper/base/`: Platform-agnostic foundation 
  - `src/scraper/amazon/`: Amazon implementation 
  - `src/scraper/__init__.py`: ScraperFactory & platform registry
- `src/utils/`: Shared utilities and performance optimization

### Configuration
- All settings controlled via modular config files in `config/` directory
- Pydantic models in `src/video/config/` for validation
- Environment variables for sensitive information

For detailed architecture information, see [Architecture](docs/architecture.md).

## Common Development Tasks

### Adding New Features

1. **New Pipeline Step**: add it to `step_runners()` and `step_dependencies()` in `src/video/producer/orchestration.py`, and to `VALID_STEPS` in `src/video/producer/state.py`
2. **New E-Commerce Platform**: Implement `BaseScraper` interface with platform-specific modules
3. **New Configuration**: Add to the Pydantic models in `src/video/config/`
4. **New Provider**: Implement provider interface with fallback support
5. **New Media Source**: Extend media fetching with attribution tracking

#### **Adding New E-Commerce Platform Example:**
```python
from src.scraper.base.models import (
    BaseProductData,
    BaseScraper,
    BaseSearchParameters,
    Platform,
    register_scraper,
)

@register_scraper(Platform.EBAY)
class EbayScraper(BaseScraper):
    # Four abstract members must be implemented, or the class cannot be
    # instantiated: `platform`, `validate_product_id`, `scrape_products`
    # and `scrape_single_product`.

    @property
    def platform(self) -> Platform:
        return Platform.EBAY

    def validate_product_id(self, product_id: str) -> bool:
        """Validate eBay item ID format"""
        return re.match(r'^[0-9]{12}$', product_id) is not None

    def scrape_products(
        self, keywords: list[str], search_params: BaseSearchParameters
    ) -> list[BaseProductData]:
        """eBay-specific implementation"""

    def scrape_single_product(self, product_id: str) -> BaseProductData | None:
        """Fetch one eBay item by id"""
```

**Architecture Requirements:**
- Extend `BaseScraper` abstract interface
- Auto-register with `@register_scraper` decorator
- Create modular platform-specific package structure
- Add platform configuration in `config/scraper.yaml`

### Performance Optimization

The project includes comprehensive performance monitoring:
- Use `make perf-report` to analyze performance
- Follow async/await patterns for I/O operations
- Implement caching for expensive operations
- Use connection pooling for HTTP requests

### Debugging

- Use `--debug` flag for detailed logging
- Check `outputs/logs/producer-<date>.log` for file logs
- Use `--step` to run specific pipeline steps
- Enable debug mode in configuration for intermediate file saving

## Getting Help

- Check existing [Issues](https://github.com/stkzlv/ContentEngineAI/issues)
- Review [Troubleshooting Guide](docs/guides/troubleshooting.md)
- Ask questions in issue discussions
- Check the [Development Guide](docs/development.md) for detailed technical information

## Code of Conduct

Be respectful and inclusive in all interactions. We want to maintain a welcoming environment for all contributors.

## Recognition

Contributors will be recognized in our changelog and repository. Thank you for helping make ContentEngineAI better!