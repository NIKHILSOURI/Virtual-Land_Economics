# -*- coding: utf-8 -*-
"""Build the IEEE-format paper (BAI 2026 official template styles) as a .docx."""
import re, zipfile, os, struct
from xml.sax.saxutils import escape

TPL_DIR = "C:/Users/Nikhil/AppData/Local/Temp/claude/D--STUDY-RESEARCH-WORKS-IIMB-BAICONF/a5a83699-a310-48a1-9acb-41dc4c2bea75/scratchpad/tplx"
OUT_DIR = "D:/STUDY/RESEARCH WORKS/IIMB BAICONF/paper/ieee"
OUT = OUT_DIR + "/Fake_Land_Real_Rules_BAI2026.docx"


# ---------------------------------------------------------------- helpers
def run(t, i=False, b=False, hl=False):
    rp = ""
    if b:
        rp += "<w:b/><w:bCs/>"
    if i:
        rp += "<w:i/><w:iCs/>"
    if hl:
        rp += '<w:highlight w:val="yellow"/>'
    rp = f"<w:rPr>{rp}</w:rPr>" if rp else ""
    return f'<w:r>{rp}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>'


def rich(text):
    """**bold** and *italic* mini-markup -> runs"""
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            out.append(run(part[2:-2], b=True))
        elif part.startswith("*"):
            out.append(run(part[1:-1], i=True))
        else:
            out.append(run(part))
    return "".join(out)


def para(style, text="", runs=None, extra=""):
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/>{extra}</w:pPr>'
    return f"<w:p>{ppr}{runs if runs is not None else rich(text)}</w:p>"


def body(t): return para("BodyText", t)
def h1(t): return para("Heading1", t)
def h2(t): return para("Heading2", t)
def bullet(t): return para("bulletlist", t)
def ref(t): return para("references", t)


def png_size(path):
    with open(path, "rb") as f:
        d = f.read(24)
    return struct.unpack(">II", d[16:24])


_img_id = [100]


def picture(rid, path, width_in):
    w, h = png_size(path)
    cx = int(width_in * 914400)
    cy = int(cx * h / w)
    _img_id[0] += 1
    n = _img_id[0]
    return (
        '<w:p><w:pPr><w:keepNext/><w:spacing w:before="60" w:after="0"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{n}" name="Picture {n}" descr="Figure {n}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{n}" name="img{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def figure(rid, path, caption, width_in=3.3):
    return picture(rid, path, width_in) + para("figurecaption", caption, extra="<w:keepLines/>")


def table(caption, header, rows, widths):
    tot = sum(widths)
    cell_b = ('<w:tcBorders><w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
              '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>')

    def cell(txt, w, style, align="center", keep=True):
        kn = "<w:keepNext/>" if keep else ""
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{cell_b}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{kn}<w:spacing w:before="20" w:after="20"/><w:jc w:val="{align}"/></w:pPr>{rich(txt)}</w:p></w:tc>')

    grid = "".join('<w:gridCol w:w="%d"/>' % w for w in widths)
    x = para("tablehead", caption, extra="<w:keepNext/>")
    x += ('<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
          '<w:tblCellMar><w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar></w:tblPr>'
          '<w:tblGrid>%s</w:tblGrid>' % (tot, grid))
    x += "<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cell(h, w, "tablecolhead") for h, w in zip(header, widths)) + "</w:tr>"
    for ri, r in enumerate(rows):
        last = ri == len(rows) - 1
        x += "<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(
            cell(c, w, "tablecopy", align=("left" if k == 0 else "center"), keep=not last) for k, (c, w) in enumerate(zip(r, widths))) + "</w:tr>"
    x += "</w:tbl>"
    return x


# ---------------------------------------------------------------- content
TITLE = "Fake Land, Real Rules in Virtual Real Estate"

ABSTRACT = (
    "Property prices in real cities follow simple rules: land closer to the center and to main roads costs more, "
    "and the prices of neighboring plots move together. Real cities also have commuting costs, planning laws, and building costs. "
    "We ask whether the same rules still work in a virtual world where none of these exist. Using 11,457 real sales of virtual land "
    "in Decentraland between 2018 and 2026, all converted to US dollars, we compare four ways of explaining prices, from a classic "
    "price-factor model to modern machine learning. We find that price falls steadily with distance from the central square and from roads. "
    "Doubling the distance to the center lowers the price by about 13 percent, and this result barely changes whichever date is used to split "
    "the data. Prices of nearby plots clearly move together, and a model that accounts for neighbors explains this pattern best. Forecasting is harder. "
    "The market rose more than ten times to a peak in late 2021 and then fell about 99 percent, and the models forecast well only when they had already "
    "seen the first year of the fall. For investors, location matters, but the market cycle matters far more.")
KEYWORDS = "geospatial analytics, hedonic pricing, virtual real estate, clustering"

B = []
B.append(h1("Introduction"))
B.append(body(
    "Real estate agents repeat one rule: location, location, location. In real cities, land near the center, near main roads, and near "
    "shops and transport costs more, and the extra price fades with distance. Economists explain this by treating a price as the sum of the value "
    "of a plot's features, an idea called hedonic pricing [1], and by the observation that land value falls as commuting costs rise with distance "
    "from the center [2], [3]. They also find that neighboring plots tend to have similar prices, because neighbors share the same surroundings [4]."))
B.append(body(
    "But real cities come with many extras: commutes, planning laws, building costs, and a limited supply of land. This makes it hard to know "
    "whether the location rules come from land itself or from these extras. Decentraland offers a rare test. It is a virtual world whose land was first sold in 2017, with "
    "90,601 plots laid out on a fixed map. Every sale is recorded publicly on the Ethereum blockchain, anyone can buy, and there is no commuting, "
    "no planning office, and no construction cost. Yet people paid real money for these plots, with typical prices reaching about 16,000 US dollars at the late-2021 peak."))
B.append(body(
    "In Decentraland, each plot of land is a digital token that can be traded on an online marketplace. Buyers pay in MANA, the platform's own currency, which can be exchanged for US dollars on public exchanges. "
    "Owners can leave a plot empty, build on it, or resell it. Because the map and every sale are public, we can see where each plot is and what it sold for."))
B.append(body(
    "Our question is simple: **do real estate rules still work on land that does not physically exist?** The closest earlier study, "
    "by Jha et al. [5], collected a rich Decentraland dataset and tested more than 20 prediction models to see which guesses prices most accurately. "
    "It did not test whether the economic rules themselves hold. That is what we do. In plain terms, we make four contributions:"))
B.append(bullet("We build a fresh, free, repeatable dataset from Decentraland's public data feeds and convert every sale into US dollars, so that land value is not mixed up with the swings of the platform's own currency."))
B.append(bullet("We test the location rules with familiar tools: price effects of distance, and a clustering score for neighboring prices."))
B.append(bullet("We compare four models, from a classic price-factor model to machine learning, on sales they have not seen."))
B.append(bullet("We show how much the answers depend on the date used to split earlier from later sales, a common but rarely reported weakness."))

B.append(table("Key Terms in Plain Words",
    ["Term", "What it means"],
    [["Hedonic pricing", "Explaining a price from the features of the item, such as its location."],
     ["Elasticity", "The percent change in price when distance rises by 1 percent."],
     ["Moran's I", "A score from -1 to +1 showing whether similar prices sit next to each other."],
     ["R-squared", "The share of price differences a model explains. 1 is perfect; below 0 is worse than guessing the average."],
     ["Cutoff date", "The date that separates earlier sales, used for learning, from later sales, used for testing."]],
    [1250, 3616]))

B.append(h1("Literature Review"))
B.append(h2("Prices and Location in Real Cities"))
B.append(body(
    "Rosen [1] showed that the price of a product can be explained by the value of its features. For housing, features include size, "
    "neighborhood quality, and location. The classic city models of Alonso [2] and Muth [3] predict that land value falls with distance from the "
    "business center. A review of about 125 housing studies by Sirmans, Macpherson, and Zietz [6] found that distance to the center is among the most "
    "common location factors, but that the size of its effect varies widely across cities, time periods, and model choices. For this reason we compare "
    "the direction and plausible size of our results with real cities, rather than claiming a match to one exact figure."))
B.append(h2("Neighbors and Clustering"))
B.append(body(
    "When similar prices sit side by side, ordinary price-factor models, which treat every sale as independent, can miss part of the picture [4]. "
    "Moran's I [7] is the standard clustering score. It ranges from -1 to +1, and a high positive value means that high prices sit near high prices. "
    "A spatial lag model adds the prices of nearby plots as an extra explanation. LeSage and Pace [8] show how to use it to forecast prices of new plots "
    "whose neighbors may be known or unknown."))
B.append(h2("Machine Learning and Virtual Land"))
B.append(body(
    "Boosted decision trees such as XGBoost [9] are strong general-purpose prediction tools, and graph neural networks such as GraphSAGE [10] "
    "learn from the features of neighboring items. Jha et al. [5] found that tree-based methods predicted Decentraland prices best. We could not find earlier work "
    "that (a) tests the clustering rule on virtual land, (b) compares the price effect of distance with real-city evidence, (c) measures prices in US dollars "
    "rather than the platform currency, and (d) checks how the results change with the choice of the train and test split. This paper addresses these gaps."))

B.append(h1("Data and Methods"))
B.append(h2("Data"))
B.append(body(
    "We used Decentraland's public data feeds [11]. The map feed gave all 92,598 map tiles with position, type (owned, road, plaza, or district), and "
    "estate membership. The marketplace feed gave 13,117 sales of land on Ethereum between 2018 and 2026. Prices are recorded in MANA, the platform's currency. "
    "Because MANA itself lost most of its value over this period, we converted each sale to US dollars using that day's MANA closing price from "
    "Yahoo Finance [12]. We removed 1,651 trades that repeated within one hour between the same two accounts, which may be artificial, and 9 extreme prices. "
    "The remaining 11,457 sales were all matched to a map position (Table II)."))
B.append(table("The Data at a Glance",
    ["Item", "Value"],
    [["Map tiles (parcels)", "92,598"], ["Land sales on Ethereum, 2018 to 2026", "13,117"],
     ["Removed: quick repeat trades / extreme prices", "1,651 / 9"], ["Sales analyzed", "11,457"],
     ["Learning sales (Oct 2018 to Dec 2022)", "10,189"], ["Testing sales (Jan 2023 to Sep 2026)", "1,268"],
     ["Median price at peak, Dec 2021 (USD)", "16,396"], ["Median price, last six months (USD)", "about 130"]],
    [3300, 1566]))
B.append(h2("Measuring Location and the Market Cycle"))
B.append(body(
    "For each sale we measured the distance to the map center (Genesis Plaza), to the nearest road, and to the nearest plaza, together with whether the plot "
    "belongs to an estate, the estate size, and the number of earlier sales of the same plot as a measure of turnover. Because prices rose and then collapsed "
    "(Fig. 1), we also included a market-cycle control made of two straight-line segments joined at the December 2021 peak. This lets the model separate "
    "where the plot is from when it was sold."))
B.append(figure("rIdFig2", OUT_DIR + "/fig_time.png",
    "Median monthly sale price of Decentraland land in US dollars (log scale). Prices rose to a peak in late 2021 and then fell by about 99 percent. The shaded area is the test period."))
B.append(h2("The Four Models"))
B.append(body(
    "**Model 1, price-factor model (OLS).** A standard regression that explains the logarithm of price from location and plot features, so that effects read as percentages. "
    "**Model 2, neighbor-aware model (SAR).** The same model plus the prices of the eight nearest sales (a plot sold twice can be its own neighbor), forecast for new sales as in [8]. "
    "**Model 3, XGBoost.** A boosted-trees machine-learning model [9] with the same inputs but no built-in idea of neighbors. "
    "**Model 4, GraphSAGE network.** A neural network [10] that learns from the features of each plot's eight nearest neighbors."))
B.append(body(
    "Put simply, the price-factor model is like a valuer who adds and subtracts amounts for each feature. The neighbor-aware model is a valuer who also looks at what the neighbors recently sold for. "
    "XGBoost and the neural network are flexible pattern finders that can learn very complex rules, which helps them fit the past but can also make them memorize it."))
B.append(h2("Testing"))
B.append(body(
    "We always trained on earlier sales and tested on later ones, because randomly mixing dates would let the model peek at future prices. Training used sales from "
    "October 2018 to December 2022 (10,189 sales), and testing used January 2023 to September 2026 (1,268 sales). We report this cutoff openly: we chose it after "
    "seeing that earlier cutoffs performed worse, so its forecasting score is not a clean pre-planned test. For that reason Section IV-F repeats the analysis with five different cutoffs. "
    "Accuracy is reported as R-squared on log prices (1 is perfect, and below 0 is worse than always guessing the average) and as the average error in dollars. "
    "Clustering was tested with Moran's I and 999 random reshuffles of the prices."))

B.append(h1("Findings"))
B.append(h2("A Boom and a Bust"))
B.append(body(
    "The biggest feature of this market is its cycle (Fig. 1). The median monthly price was roughly 500 to 1,000 US dollars in 2018 to 2020, climbed above 16,000 "
    "dollars in December 2021, and then fell to about 130 dollars in 2026, a drop of about 99 percent. No location advantage can offset a fall of this size."))
B.append(h2("Location Rules Hold"))
B.append(body(
    "Table III shows how price changes with distance. For distances, the figures are elasticities: a 1 percent increase in distance changes price by that many percent. "
    "Doubling the distance to the center lowers the price by about 13 percent, doubling the distance to the nearest road lowers it by about 13 percent, and doubling the distance "
    "to the nearest plaza lowers it by about 6.5 percent (each figure is 2 raised to the elasticity, minus 1). All three effects are statistically strong; the ranges in Table III allow for the same plot being sold more than once, by clustering errors by plot. Plots that had been sold many times before were "
    "about 6 percent cheaper for each earlier sale, which suggests heavily traded plots were more often generic speculative inventory than prized holdings. Larger estates sold for a little more per plot, "
    "about 0.5 percent per extra plot."))
B.append(table("Price Effects of Distance (Price-Factor Model)",
    ["Distance to", "Elasticity", "95% range", "Doubling distance"],
    [["Center (Genesis Plaza)", "-0.206", "-0.253 to -0.159", "about -13.3%"],
     ["Nearest road", "-0.203", "-0.226 to -0.180", "about -13.1%"],
     ["Nearest plaza", "-0.097", "-0.132 to -0.062", "about -6.5%"]],
    [1500, 900, 1350, 1116]))
B.append(figure("rIdFig1", OUT_DIR + "/fig_3d_landscape.png",
    "Three-dimensional view of the Decentraland map. Each bar is a block of the map; its height is the typical price there relative to a typical sale in the same quarter "
    "(1.0 is typical, heights capped at 3.0). Prices peak near the center and along main corridors and are lowest at the edges.", width_in=3.3))
B.append(body(
    "Fig. 2 shows the same result as a landscape. Prices are tallest near the center and along the main corridors and lowest at the edges of the map. "
    "The direction agrees with city theory [2], [3], and the pattern appears in a world with no commuting and no planning rules. Because real-city studies "
    "report effects of very different sizes [6], we judge our estimates to be plausible in direction and size, not an exact match. These are associations, not proof of cause."))
B.append(figure("rIdFig3", OUT_DIR + "/fig_3d_surface.png",
    "Model-estimated price of a typical plot by distance from the center and year of sale. The slope away from the center is the location effect; the tall ridge around 2021 and 2022 is the market cycle. "
    "Values after 2022 are forecasts, because the model was fitted on sales up to December 2022.", width_in=3.3))
B.append(body(
    "To make this concrete, take two otherwise identical plots. The one 100 steps from the center is expected to sell for about 37 percent less than the one 10 steps from the center "
    "(a step is one plot along the map grid). A plot 10 steps from the nearest road is expected to sell for about 29 percent less than a plot right next to a road. "
    "Fig. 3 puts location and timing in one picture. It shows the model's estimated price of a typical plot by its distance from the center and the year of sale. In December 2021 such a plot "
    "10 steps from the center was estimated at about 15,900 dollars and one 100 steps away at about 10,100 dollars, a gap of about 37 percent. By September 2026 the nearer plot was estimated at about "
    "170 dollars, a fall of more than 98 percent. The ridge of the market cycle is far taller than the slope from center to edge, which is the central message of this paper."))
B.append(h2("Neighboring Prices Move Together"))
B.append(body(
    "Table IV shows the clustering score. Raw prices are clearly clustered (0.384). After accounting for location features, a clear clustering remains (0.275). "
    "The neighbor-aware model cuts it to 0.138, about half the level left by the price-factor model. In other words, location features explain part, but not all, "
    "of why neighbors have similar prices, and a model that looks at neighbors captures more. All scores are statistically significant (p = 0.001, the smallest value possible with 999 reshuffles). Because plots can be sold more than once, and a plot's earlier sale counts as a nearby sale, we repeated the check using one randomly chosen sale per plot (6,071 plots, five draws). The scores were lower, 0.32 for raw prices, 0.23 for price-factor model errors and 0.11 for neighbor-aware model errors, but in the same order, so repeat sales raise the level and do not create the pattern."))
B.append(table("Clustering Left in Prices and in Model Errors (Training Sales)",
    ["What is measured", "Moran's I"],
    [["Raw prices", "0.384"], ["Price-factor model errors", "0.275"], ["Neighbor-aware model errors", "**0.138**"],
     ["XGBoost errors", "0.169"], ["GraphSAGE errors", "0.190"]],
    [3000, 1866]))
B.append(h2("Model Comparison"))
B.append(body(
    "Table V compares the four models. On the sales used for learning, XGBoost fits almost perfectly (0.98) and the others fit moderately (0.68 to 0.81). On the later "
    "sales, the simple models do best: the price-factor model reaches 0.68 with an average error of 604 dollars, and the neighbor-aware model reaches 0.65 with an average error of 563 dollars. "
    "XGBoost falls below zero (-1.10) and the neural network falls much further (-7.33). Highly flexible models can memorize the past, here including which parts of the map happened to be sold during the "
    "boom. We suspect that tree models cannot predict price levels they have never seen, and that the neural network's averaging over neighbors mixes sales from different phases of the cycle, "
    "but we have not tested these two explanations."))
B.append(table("Accuracy on Earlier and Later Sales (R-squared)",
    ["Model", "Earlier sales", "Later sales", "Error, later (USD)"],
    [["Price-factor (OLS)", "0.68", "**0.68**", "604"], ["Neighbor-aware (SAR)", "0.71", "0.65", "**563**"],
     ["XGBoost", "0.98", "-1.10", "1,405"], ["GraphSAGE network", "0.81", "-7.33", "12,102"]],
    [1700, 1000, 1000, 1166]))
B.append(h2("Why Would Location Matter Here?"))
B.append(body(
    "Nobody commutes to a virtual plot, so why would distance matter? We cannot test the reasons with our data, but three are plausible. Visitors move through plazas and along roads, "
    "so plots there may attract more attention and traffic. The center is the best-known part of the map and is easy to describe and advertise. And buyers may carry habits from real property into a new market. "
    "These are untested ideas, and they are a useful starting point for future research."))
B.append(h2("How Much Does the Cutoff Date Matter?"))
B.append(body(
    "Table VI repeats the price-factor model with five different cutoff dates. The distance effect is very stable. The effect of distance to the center stays between -0.205 and "
    "-0.217, and the road and plaza effects barely move, whatever the cutoff. Forecast accuracy is not stable: it ranges from -49.8 to 0.68. When the training period contains little of the 2022 fall, "
    "the model extrapolates the earlier rise into a collapsing market and fails badly. Forecasting works only once the training period includes roughly the first year of the decline. So we do not claim that these models forecast well in general."))
B.append(table("Results for Five Different Cutoff Dates (Price-Factor Model)",
    ["Cutoff", "Test sales", "Center effect", "R-squared, later"],
    [["April 2022", "2,176", "-0.217", "-49.78"], ["July 2022", "1,685", "-0.214", "-4.43"], ["October 2022", "1,471", "-0.214", "-0.75"],
     ["**January 2023 (main)**", "1,268", "-0.206", "**0.68**"], ["July 2023", "996", "-0.205", "0.45"]],
    [1700, 1000, 1100, 1066]))

B.append(h1("Conclusion and Implications"))
B.append(body(
    "We asked whether real estate rules still work on land that does not physically exist. The answer is a qualified yes. In Decentraland, price falls with distance from the center, "
    "roads, and plazas, in the direction city theory predicts, and nearby plots have clustered prices. The distance effect is stable across every cutoff date we tried. "
    "This suggests that location premiums can arise from buyer behavior alone, without commuting or zoning, although we show association and not cause."))
B.append(body(
    "**For investors,** location matters: doubling the distance from the center cost about 13 percent of the price. But the market cycle mattered far more. A 99 percent fall "
    "in median price from the peak cannot be offset by a good address, so timing and risk limits deserve at least as much attention as location. "
    "**For platform designers,** the placement of landmarks, roads, and plazas has measurable effects on the value of surrounding land, which is a tool for shaping the in-world economy. "
    "**For analysts,** simple and explainable models forecast best in our test, and highly flexible models fitted the past best but failed on later sales. Any valuation tool for a young, volatile market "
    "should be tested across a period of sharp change and with more than one cutoff date."))
B.append(body("A short checklist for managers considering virtual land follows."))
B.append(bullet("Check the location: distance to the center, to roads, and to plazas still shifts prices by double-digit percentages."))
B.append(bullet("Check the timing: where the market stands in its cycle can matter more than where the plot is."))
B.append(bullet("Limit the exposure: a fall of about 99 percent has happened, so size positions to what can be lost."))
B.append(bullet("Test any forecasting tool on a period that includes a sharp change, and with several cutoff dates, before trusting it."))
B.append(body(
    "**Limitations.** The study covers one platform. The main cutoff was chosen after seeing weaker results, and forecast accuracy depends strongly on it. "
    "We have no information about what is built on each plot, which may affect price. The comparison with real cities is qualitative. "
    "Future work could repeat the analysis on The Sandbox, use cutoffs fixed in advance, and build a neural network that ignores neighbors sold in very different periods. "
    "The data are public, and the code is available from the author on request."))
B.append(para("Heading5", "References", extra='<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>'))

REFS = [
    "S. Rosen, “Hedonic prices and implicit markets: Product differentiation in pure competition,” *J. Polit. Econ.*, vol. 82, no. 1, pp. 34–55, 1974.",
    "W. Alonso, *Location and Land Use: Toward a General Theory of Land Rent*. Cambridge, MA, USA: Harvard Univ. Press, 1964.",
    "R. F. Muth, *Cities and Housing*. Chicago, IL, USA: Univ. Chicago Press, 1969.",
    "L. Anselin, *Spatial Econometrics: Methods and Models*. Dordrecht, The Netherlands: Kluwer, 1988.",
    "D. Jha, A. K. Bhagat, R. Halder, R. N. Paramanik, and C. M. Kumar, “Exploring the Decentraland economy: Multifaceted parcel attributes, key insights, and benchmarking,” arXiv:2404.07533, 2024.",
    "G. S. Sirmans, D. A. Macpherson, and E. N. Zietz, “The composition of hedonic pricing models,” *J. Real Estate Lit.*, vol. 13, no. 1, pp. 3–43, 2005.",
    "P. A. P. Moran, “Notes on continuous stochastic phenomena,” *Biometrika*, vol. 37, no. 1/2, pp. 17–23, 1950.",
    "J. LeSage and R. K. Pace, *Introduction to Spatial Econometrics*. Boca Raton, FL, USA: CRC Press, 2009.",
    "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, 2016, pp. 785–794.",
    "W. L. Hamilton, R. Ying, and J. Leskovec, “Inductive representation learning on large graphs,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 30, 2017.",
    "Decentraland Foundation, “Decentraland developer documentation: APIs.” docs.decentraland.org/apis (accessed Sep. 2026).",
    "Yahoo Finance, “Decentraland USD (MANA-USD) historical data.” finance.yahoo.com (accessed Sep. 2026).",
]
for r_ in REFS:
    B.append(ref(r_))


# ---------------------------------------------------------------- front matter
def hlrun(t): return run(t, hl=True)


def author_block(lines):
    runs = ""
    for n, l in enumerate(lines):
        runs += (("<w:r><w:br/></w:r>") if n else "") + run(l, b=(n == 0))
    return runs


SECT_TITLE = ('<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="0" w:after="0"/><w:sectPr>'
              '<w:pgSz w:w="11906" w:h="16838" w:code="9"/><w:pgMar w:top="540" w:right="893" w:bottom="1440" w:left="893" w:header="720" w:footer="720" w:gutter="0"/>'
              '<w:cols w:space="720"/><w:docGrid w:linePitch="360"/></w:sectPr></w:pPr></w:p>')
SECT_AUTH = ('<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="0" w:after="0"/><w:sectPr><w:type w:val="continuous"/>'
             '<w:pgSz w:w="11906" w:h="16838" w:code="9"/><w:pgMar w:top="450" w:right="893" w:bottom="1440" w:left="893" w:header="720" w:footer="720" w:gutter="0"/>'
             '<w:cols w:num="2" w:space="720"/><w:docGrid w:linePitch="360"/></w:sectPr></w:pPr></w:p>')
A1 = ["Yalamati Nikhil Souri", "Student", "IIT Guwahati", "Anantapur, India", "mymedia.yns@gmail.com"]
A2 = ["Bindela Ajay Kumar Reddy", "Student", "Blekinge Institute of Technology", "Karlskrona, Sweden", "ajayreddyar110@gmail.com"]
FRONT = [para("papertitle", runs=run(TITLE)), SECT_TITLE,
         para("Author", extra='<w:spacing w:before="60" w:after="0"/>',
              runs=author_block(A1) + '<w:r><w:br w:type="column"/></w:r>' + author_block(A2)),
         SECT_AUTH]
SECT1 = ""
ABS = (para("Abstract", runs=run("Abstract—", i=True, b=True) + run(ABSTRACT, b=True)) +
       para("Keywords", runs=run("Keywords—", i=True, b=True) + run(KEYWORDS, b=True)))
FINAL_SECT = ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="11906" w:h="16838" w:code="9"/>'
              '<w:pgMar w:top="1080" w:right="907" w:bottom="1440" w:left="907" w:header="720" w:footer="720" w:gutter="0"/>'
              '<w:cols w:num="2" w:space="360"/><w:docGrid w:linePitch="360"/></w:sectPr>')

# ---------------------------------------------------------------- package
src = open(TPL_DIR + "/word/document.xml", encoding="utf-8").read()
root_open = src[:src.index("<w:body>")] + "<w:body>"
doc = root_open + "".join(FRONT) + SECT1 + ABS + "".join(B) + FINAL_SECT + "</w:body></w:document>"

os.makedirs(OUT_DIR, exist_ok=True)
rels = open(TPL_DIR + "/word/_rels/document.xml.rels", encoding="utf-8").read()
rels = rels.replace(
    "</Relationships>",
    '<Relationship Id="rIdFig1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/fig_3d_landscape.png"/>'
    '<Relationship Id="rIdFig2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/fig_time.png"/>'
    '<Relationship Id="rIdFig3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/fig_3d_surface.png"/></Relationships>')
ct = open(TPL_DIR + "/[Content_Types].xml", encoding="utf-8").read()
if 'Extension="png"' not in ct:
    ct = ct.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)

skip = ("[Content_Types].xml", "word/document.xml", "word/_rels/document.xml.rels", "docProps/core.xml")
core_p = TPL_DIR + "/docProps/core.xml"
core = open(core_p, encoding="utf-8").read() if os.path.exists(core_p) else None
if core:
    core = re.sub(r"<dc:title>.*?</dc:title>|<dc:title/>", "<dc:title>" + TITLE + "</dc:title>", core)
    if "<dc:title>" not in core:
        core = core.replace("</cp:coreProperties>", "<dc:title>" + TITLE + "</dc:title></cp:coreProperties>")
    core = re.sub(r"<dc:creator>.*?</dc:creator>|<dc:creator/>", "<dc:creator></dc:creator>", core)
    core = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>|<cp:lastModifiedBy/>", "<cp:lastModifiedBy></cp:lastModifiedBy>", core)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", ct)
    for dp, dn, fn in os.walk(TPL_DIR):
        for f in fn:
            full = os.path.join(dp, f)
            rel = os.path.relpath(full, TPL_DIR).replace("\\", "/")
            if rel in skip:
                continue
            z.write(full, rel)
    z.writestr("word/document.xml", doc)
    if core:
        z.writestr("docProps/core.xml", core)
    z.writestr("word/_rels/document.xml.rels", rels)
    z.write(OUT_DIR + "/fig_3d_landscape.png", "word/media/fig_3d_landscape.png")
    z.write(OUT_DIR + "/fig_time.png", "word/media/fig_time.png")
    z.write(OUT_DIR + "/fig_3d_surface.png", "word/media/fig_3d_surface.png")
print("wrote", OUT)
print("body words (incl. tables/captions):", len(re.sub(r"<[^>]+>", " ", "".join(B)).split()), "| abstract words:", len(ABSTRACT.split()))
