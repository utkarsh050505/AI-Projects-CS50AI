import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """
    links = corpus[page]

    if len(links) == 0:
        dic = dict()
        n_pages = len(corpus)
        for i in corpus:
            dic[i] = (1 / n_pages)
        return dic

    else:
        dic = dict()
        n_pages = len(corpus)
        n_links = len(links)

        for curr_page in corpus:
            if curr_page in links:
                dic[curr_page] = ((1 - damping_factor) * (1 / n_pages) + (damping_factor * (1 / n_links)))
            else:
                dic[curr_page] = ((1 - damping_factor) * (1 / n_pages))

        return dic


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    estimate = dict()
    curr_page = random.choice(list(corpus.keys()))
    transition_prob = transition_model(corpus, curr_page, damping_factor)

    for i in corpus:
        estimate[i] = 0

    for i in range(n):
        pages = list(transition_prob.keys())
        weights = list(transition_prob.values())
        choice = random.choices(pages, weights=weights, k=1)[0]
        estimate[choice] += 1
        curr_page = choice
        transition_prob = transition_model(corpus, curr_page, damping_factor)

    for i in estimate:
        estimate[i] /= n

    return estimate


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    page_rank = dict()
    for i in corpus:
        page_rank[i] = (1 / len(corpus))

    num_links = dict()
    for i in corpus:
        if len(corpus[i]) == 0:
            num_links[i] = len(corpus)
        else:
            num_links[i] = len(corpus[i])

    links_to_page = dict()
    for i in corpus:
        for j in corpus[i]:
            if j == i:
                continue
            else:
                if j in links_to_page:
                    links_to_page[j].add(i)
                else:
                    links_to_page[j] = {i}

    while True:
        new_pr = {}
        for i in page_rank:
            new_pr[i] = ((1 - damping_factor)/len(corpus))
            if i in links_to_page:
                for j in links_to_page[i]:
                    new_pr[i] += damping_factor * (page_rank[j]/num_links[j])

        nums_converged = 0
        for i in page_rank:
            if abs(new_pr[i] - page_rank[i]) < 0.001:
                nums_converged += 1

        page_rank = new_pr

        if nums_converged == len(corpus):
            break

    return page_rank

if __name__ == "__main__":
    main()
