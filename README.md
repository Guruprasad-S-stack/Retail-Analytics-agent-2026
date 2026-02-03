# Retail Returns Analytics Platform

A multi-agent AI system for retail returns management, analytics, and forecasting using LLM-powered agents and semantic search.

---

## Local Setup Guide

### Prerequisites
- Python 3.10+
- Git
- API key for Google Gemini or OpenAI

### Installation

**1. Clone Repository**
```bash
git clone https://github.com/YOUR-USERNAME/retail-returns-analytics.git
cd retail-returns-analytics
```

**2. Create Virtual Environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure Environment**

Create `.env` file in project root:
```env
# API Keys (at least one required)
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here

# LLM Configuration
USE_GEMINI=true
GEMINI_MODEL=models/gemini-2.0-flash-exp
OPENAI_MODEL=gpt-4o-mini
```

**5. Initialize Database and Vector Store**
```bash
python src/utils/init_db.py
```

This creates:
- SQLite database at `Data/returns.db`
- FAISS vector store at `Data/vector_store/`
- Ingests sample data (103 records)

**6. Run Application**
```bash
streamlit run app.py
```

Access at `http://localhost:8501`

---

## Architecture

```
┌─────────────────────────────────────────┐
│           Streamlit UI                   │
│        (Chat Interface)                  │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│     MCP style Coordinator Agent                 │
│  • Intent Classification (LLM)          │
│  • Parameter Extraction (LLM)           │
│  • Agent Routing                        │
│  • Response Synthesis                   │
└─┬──────────┬──────────┬─────────────────┘
  │          │          │
  ▼          ▼          ▼
┌────────┐ ┌────────┐ ┌──────────┐
│Retrieval│ │Report │ │Forecasting│
│ Agent  │ │Agent  │ │  Agent   │
└───┬────┘ └───┬────┘ └────┬─────┘
    │          │           │
    └──────────┴───────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│         Data Layer                       │
│  • SQLite Database                      │
│  • FAISS Vector Store                   │
└─────────────────────────────────────────┘
```

### System Components

**Coordinator**
- Central orchestrator managing agent routing
- LLM-based intent classification: `RECORD`, `ANALYTICS`, `FORECAST`, `SEARCH`, `UNCLEAR`
- Extracts structured parameters from natural language queries
- Maintains conversation history (Python list, not LangChain memory chains)
- Synthesizes RAG search results into business insights

**Data Storage**
- **SQLite**: Structured return records (order_id, product, store, date, cost, reason, status)
- **FAISS**: Semantic embeddings for similarity search
- **Persistent**: All data survives application restarts

**LLM Integration**
- Primary: Google Gemini (`gemini-2.5-flash`, `gemini-1.5-flash`)
- Usage: Intent classification, parameter extraction, insight generation, data parsing


## Agent Details

### Retrieval Agent

**Purpose**: Process return requests and perform semantic search

**Capabilities**:
- Conversational data collection via multi-turn dialogue
- Context-aware field normalization (typo correction, standardization)
- Duplicate detection by order ID
- Semantic search across historical returns

**Tools**:
- **SQLite** (SQLAlchemy ORM): CRUD operations for return records
- **FAISS**: Vector similarity search with cosine distance
- **Google/OpenAI Embeddings**: Text vectorization
- **LLM**: Data extraction, currency parsing, discount calculations

**Implementation Details**:

*Data Normalization*
- Loads database schema on startup (unique stores, products, categories, top 20 return reasons)
- Passes schema context to LLM during extraction
- LLM matches user input to existing values (e.g., "Sunyvile town" → "Sunnyvale Town")
- Schema cache refreshed every 50 insertions

*Workflow*:
1. User initiates return conversation
2. Agent collects: product, store, reason, cost (with discount handling)
3. LLM extracts and normalizes structured data
4. Validates for duplicates
5. Inserts into database and updates vector store

*RAG Search*:
- FAISS indexes all return records as embeddings
- Semantic search retrieves top-k similar returns
- Coordinator synthesizes results into natural language insights

---

### Report Agent

**Purpose**: Generate analytics insights and Excel reports

**Capabilities**:
- Flexible date range interpretation (calendar years, quarters, fiscal years, relative periods)
- Multi-dimensional filtering (product, category, store, time)
- Context-aware analysis (shows filtered results as percentage of total)
- Excel report generation with formatted tables

**Tools**:
- **SQLite**: Query execution with dynamic filters
- **Pandas**: Data aggregation and statistics
- **OpenPyXL**: Excel file generation
- **LLM**: Query parsing, date interpretation, insight synthesis

**Implementation Details**:

*Date Range Handling* (LLM-based, not rule-based):
- Calendar year: "calendar year 2025" → `2025-01-01` to `2025-12-31`
- Date ranges: "between Jan-March 2025" → `2025-01-01` to `2025-03-31`
- Quarters: "Q1 2025" → `2025-01-01` to `2025-03-31`
- Fiscal year: "FY 2025-26" → `2025-04-01` to `2026-03-31`
- Relative: "past 30 days" (calculated from current date)
- Default: Last 30 days if unspecified

*Query Processing*:
1. LLM extracts `start_date`, `end_date`, and filters from natural language
2. Validates parameters (date format, logical consistency)
3. Queries database with filters
4. Calculates context (e.g., "8 out of 103 returns" when filtering)
5. LLM generates insights from data summary
6. Creates Excel report if requested (in-memory BytesIO)

*Conversation Memory*:
- Extracts parameters from recent conversation history (last 10 messages)
- Enables follow-up queries: "generate Excel report" uses previous query parameters

*Excel Reports*:
- Summary sheet: Total returns, cost, averages, date range
- Detailed data: All fields with auto-filters
- Professional formatting with headers

---

### Forecasting Agent

**Purpose**: Predict future return volumes using time series methods

**Capabilities**:
- Multiple aggregation types (daily volume, product-specific, category, store, cost)
- Handles intermittent demand patterns
- Generates visual forecasts with historical comparison
- 7-day forecast horizon

**Tools**:
- **SQLite**: Query historical data aggregated by date
- **Pandas**: Time series preparation, date filling
- **NumPy**: Mathematical calculations
- **Matplotlib**: Forecast visualization
- **LLM**: Parameter extraction from natural language

**Implementation Details**:

*Data Preparation*:
1. Aggregates returns by date from database
2. Fills missing dates with zero (explicit zero demand, not missing data)
3. Extracts temporal features: day of week, previous day's demand, 7-day moving average

*Forecasting Methodology: Conditional Croston's Method*

Retail returns exhibit **intermittent demand**: many zero-return days interspersed with variable non-zero days. Standard time series methods (moving averages, ARIMA) fail because they treat zeros as low values rather than structural absence of demand.

**Solution: Two-Stage Conditional Model**

*Stage 1: Probability of Non-Zero Demand*
```
P(return > 0 | day_of_week, prev_day_demand)
```

Factors:
- **Day-of-week pattern**: Historical frequency of non-zero returns per weekday
- **Autocorrelation**: If previous day had returns, current day more likely (1.1x multiplier)
- **Base rate**: Overall proportion of non-zero days in historical data

*Stage 2: Demand Size Given Non-Zero*
```
E[demand | demand > 0] = mean(non_zero_returns) + trend_adjustment
```

Calculated from:
- Mean of historical non-zero returns only
- 7-day moving average trend
- Linear trend component

*Combined Forecast*
```
Daily Forecast = P(return > 0) × E[demand | demand > 0]
```

*Recursive Execution*:
- Each forecast day uses previous day's prediction
- Maintains conditional dependencies across horizon
- Updates moving averages with forecasted values

**Mathematical Example**:
```
Historical data: [0, 0, 2, 0, 1, 0, 3]

Non-zero probability:
- Base rate: 3/7 = 0.43
- Monday factor: 0.5 (fewer returns historically)
- Previous day: 0 returns → 0.9x multiplier
- P(return > 0) = 0.43 × 0.5 × 0.9 = 0.19

Non-zero mean:
- Non-zero values: [2, 1, 3]
- Mean: 2.0
- Trend: +0.1/day

Forecast = 0.19 × 2.1 = 0.4 returns
```

*Output Format*:
- **Daily values**: Shown as decimals (probabilistic forecasts)
- **Weekly total**: Rounded for planning purposes
- **Visualization**: Line chart with historical (blue) + forecast (orange dashed)
- **Disclaimer**: "Daily values represent probability × average demand. Use weekly forecast for planning."

**Why This Approach**:
- Handles intermittent demand correctly (unlike simple moving averages)
- Captures day-of-week seasonality
- Models autocorrelation (consecutive return days)
- No ML training required (suitable for small datasets)
- Interpretable and transparent

**Limitations**:
- Assumes stationarity (patterns don't drastically shift)
- Limited to 7-day horizon (longer-term uncertainty too high)
- No external factors (promotions, seasonality beyond day-of-week)
- No confidence intervals (point forecasts only)

---

## Assumptions

1. **Currency**: New Taiwan Dollar (NTD) is the default. All costs displayed as `NT$`.

2. **Data Scope**: Historical data spans January 2025 to March 29, 2025 (100 sample records).

3. **Calendar Year Interpretation**: "Calendar year 2025" means full year (`2025-01-01` to `2025-12-31`), not year-to-date.

4. **Vector Store**: FAISS CPU-only version for compatibility. Embeddings generated once during initialization; new returns added incrementally.

5. **Zero Returns**: Days with zero returns are actual zero demand, not missing data. This is explicitly modeled in forecasting.

---

## Out of Scope / Limitations

### Not Implemented

**Cross-Agent State Management**
- Agents operate independently
- No shared state or inter-agent communication
- Coordinator routes but doesn't maintain cross-agent context


**Comprehensive Testing**
- No formal test suite
- Limited edge case coverage
- Manual testing only

**Authentication**
- No user management or login
- Single shared database
- No role-based access control

**Real-Time Integration**
- No webhooks or external system sync
- Manual CSV upload for bulk data
- No automated data refresh

**Advanced Forecasting**
- No ML models (LSTM, Prophet, XGBoost)
- No confidence intervals
- Limited to 7-day horizon
- No external factor modeling (promotions, holidays, seasonality)

**Audit & Logging**
- No detailed audit trails
- Limited agent decision tracking
- No user action history

### Technical Limitations

**Scalability**
- SQLite unsuitable for high concurrency
- In-memory Excel generation limited by RAM
- No horizontal scaling

**Vector Store**
- FAISS CPU-only (slower than GPU)
- No incremental index updates (rebuilds on restart)

**LLM Costs**
- No rate limiting
- No cost tracking
- All requests incur API charges

**Data Validation**
- LLM-based parsing occasionally fails
- Limited schema enforcement
- No data quality scoring

---

## Usage Examples

### Processing a Return
```
User: I'd like to return a camera from Harbor Point
Agent: What was the reason for the return?
User: Broken screen
Agent: What was the original purchase price?
User: 700 before discount
Agent: Return processed successfully.
        Return ID: R-20260202223335-0104
        Store: Harbor Point
        Cost: NT$700.00
```

### Analytics Query
```
User: Show me laptop returns in calendar year 2025
Agent: In calendar year 2025, there were 5 laptop returns (7.5% of 67 total returns),
       costing NT$4,781.00. Top reasons: Battery Issue, Performance Issues, Warranty Claim.
       Primary stores: Sunnyvale Town (2), Riverdale Outlet (2).
```

### Forecasting
```
User: Forecast daily return volume for next week
Agent: Forecasted Weekly Total: 8 returns
       
       Daily Breakdown:
       Mon: 1.1 | Tue: 1.2 | Wed: 1.3 | Thu: 1.1 | Fri: 1.2 | Sat: 1.0 | Sun: 1.0
       
       [Displays chart with historical data + forecast line]
       
       Note: Daily values represent probability × average demand. Use weekly total for planning.
```

### Semantic Search
```
User: What are similar battery issues?
Agent: Found 8 relevant returns with battery-related issues. Most common: "Battery Issue" (3 cases),
       "Performance Issues" (2 cases). Total cost impact: NT$1,200. Affected stores: Sunnyvale Town (3),
       Harbor Point (2). Consider investigating battery supplier quality.
```

---

## Technology Stack

- **UI**: Streamlit
- **LLM Framework**: LangChain
- **LLM Providers**: Google Gemini, OpenAI
- **Database**: SQLite (SQLAlchemy ORM)
- **Vector Store**: FAISS
- **Embeddings**: Google GenerativeAI Embeddings, OpenAI Embeddings
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib
- **Excel Export**: OpenPyXL
- **Environment**: python-dotenv

---

## License

MIT License

---

**Version**: 1.0.0  
**Last Updated**: February 2026
